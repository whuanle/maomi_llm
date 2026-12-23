using System.Diagnostics;
using System.Globalization;
using System.Threading.RateLimiting;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;
using V4 = Maomi.LLM.Runtime.Models.Jev.JevOS;
using Q4 = Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;
using V5 = Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

namespace Maomi.LLM.Web;

internal sealed record DecisionCapacity(int CpuLimit, int ActiveCompute, int PeakCompute, int Workers,
    int Running, int QueueLimit, int Queued, int QueueTimeoutMs, long Rejected, long Expired, long ControlledBytes);

// Only an admitted request creates a session and reserves inference scratch.
// All five adapters share the same CPU permits, including projection helpers.
internal sealed class DecisionDispatcher : IAsyncDisposable
{
    private readonly MemoryBudget _budget;
    private readonly Lazy<InferenceRuntime> _runtime;
    private readonly ConcurrencyLimiter _admission;
    private readonly int _workers, _queueLimit, _queueTimeoutMs;
    private readonly bool _int8, _prepack;
    private long _rejected, _expired;

    public DecisionDispatcher(IConfiguration config)
    {
        int Read(string key, int fallback, int minimum, int maximum)
        {
            string name = "MAOMI_DECISION_" + key;
            if (config[name] is not { } text) return fallback;
            if (int.TryParse(text, out int value) && value >= minimum && value <= maximum) return value;
            throw new InvalidOperationException($"{name} must be between {minimum} and {maximum}.");
        }

        int available = Environment.ProcessorCount;
        int cpu = Read("CPU", Math.Clamp(available - 1, 1, 4), 1, available);
        _workers = Read("WORKERS", Math.Min(2, cpu), 1, cpu);
        _queueLimit = Read("QUEUE", 16, 0, 4096);
        _queueTimeoutMs = Read("QUEUE_MS", 5000, 1, 600000);
        _int8 = Read("INT8", 0, 0, 1) == 1;
        _prepack = Read("PREPACK", 0, 0, 1) == 1;
        if (_prepack && !_int8)
            throw new InvalidOperationException("MAOMI_DECISION_PREPACK requires MAOMI_DECISION_INT8=1.");

        // Controlled bytes include mapped model files. Only active workers can own arenas.
        _budget = new MemoryBudget(8L * 1024 * 1024 * 1024, _workers, cpu);
        _admission = new ConcurrencyLimiter(new()
        {
            PermitLimit = _workers,
            QueueLimit = _queueLimit,
            QueueProcessingOrder = QueueProcessingOrder.OldestFirst
        });
        _runtime = new(() => new InferenceRuntime(_budget, new()
        {
            WorkerCount = _workers, MaxSessions = _workers, MaxQueuedTasks = 0, MaxTerminalRecords = 0,
            MaxWorkspaceBytes = 128 * 1024 * 1024, UseDedicatedWorkers = true
        }));
    }

    public DecisionCapacity Snapshot()
    {
        var stats = _admission.GetStatistics()!;
        var cpu = _budget.CpuScheduler;
        return new(cpu.MaxConcurrency, cpu.ActiveCompute, cpu.HighWaterCompute, _workers,
            _workers - (int)stats.CurrentAvailablePermits, _queueLimit, (int)stats.CurrentQueuedCount,
            _queueTimeoutMs, Interlocked.Read(ref _rejected), Interlocked.Read(ref _expired), _budget.ReservedBytes);
    }

    public Adapter? Find(string id) => id switch
    {
        "jevos-v4" => Bind("decisions", V4.JevOsRuntime.CreateEngineOptions(),
            _prepack ? V4.JevOsRuntime.PackedInt8Adapter :
            _int8 ? V4.JevOsRuntime.Int8Adapter : V4.JevOsRuntime.Adapter),
        "jevos-v4-q4" => Bind("decisions", Q4.JevOsRuntime.CreateEngineOptions(), Q4.JevOsRuntime.Adapter),
        "jevos-v5" => Bind("decisions", V5.JevOsRuntime.CreateEngineOptions(),
            _prepack ? V5.JevOsRuntime.PackedInt8Adapter :
            _int8 ? V5.JevOsRuntime.Int8Adapter : V5.JevOsRuntime.Adapter),
        "verdict-small" => Bind("classifications", VerdictSmallRuntime.CreateEngineOptions(), VerdictSmallRuntime.Adapter),
        "watt-flash-0.1" => Bind("classifications", WattFlashRuntime.CreateEngineOptions(), WattFlashRuntime.Adapter),
        _ => null
    };

    private Adapter Bind(string task, EngineOptions options, ModelAdapter adapter)
    {
        var loader = new ModelLoader(options with
        {
            MaxControlledBytes = _budget.CapacityBytes,
            MaxSessions = _workers,
            MaxCpuConcurrency = _budget.CpuScheduler.MaxConcurrency
        }, _budget, new ModelAdapterRegistry(adapter));
        return new(task, (path, token) =>
        {
            if (_int8 && adapter == Q4.JevOsRuntime.Adapter && !Q4.JevOsRuntime.SupportsInt8Activations(loader.Kernels))
                throw new PlatformNotSupportedException("JevOS Q4 INT8 requires AVX2, FMA and AVX-VNNI.");
            return loader.Load(path, token);
        });
    }

    public async Task<IResult> Run<T>(HttpContext context, CancellationToken unloaded, Func<Task<T>> execute)
    {
        long start = Stopwatch.GetTimestamp();
        var response = context.Response;
        var token = context.RequestAborted;
        RateLimitLease lease;
        TimeSpan elapsed;
        try
        {
            using var wait = CancellationTokenSource.CreateLinkedTokenSource(token, unloaded);
            wait.CancelAfter(_queueTimeoutMs);
            lease = await _admission.AcquireAsync(1, wait.Token);
        }
        catch (OperationCanceledException) when (!token.IsCancellationRequested)
        {
            if (unloaded.IsCancellationRequested) return Results.Conflict();
            Interlocked.Increment(ref _expired);
            return Busy(response);
        }
        finally
        {
            elapsed = Stopwatch.GetElapsedTime(start);
            response.Headers["X-Maomi-Queue-Ms"] = elapsed.TotalMilliseconds
                .ToString("F3", CultureInfo.InvariantCulture);
        }

        using (lease)
        {
            if (!lease.IsAcquired)
            {
                Interlocked.Increment(ref _rejected);
                return Busy(response);
            }
            if (unloaded.IsCancellationRequested) return Results.Conflict();
            token.ThrowIfCancellationRequested();
            // A delayed timer must not admit stale work after a busy period.
            if (elapsed.TotalMilliseconds >= _queueTimeoutMs)
            {
                Interlocked.Increment(ref _expired);
                return Busy(response);
            }
            try { return Results.Ok(await execute()); }
            catch (EngineException e) when (e.Code == EngineError.ModelClosing) { return Results.Conflict(); }
            catch (EngineException e) when (e.Code == EngineError.BudgetExceeded)
            {
                Interlocked.Increment(ref _rejected);
                return Busy(response);
            }
        }
    }

    private static IResult Busy(HttpResponse response)
    {
        response.Headers.RetryAfter = "1";
        return Results.StatusCode(StatusCodes.Status429TooManyRequests);
    }

    public async Task<Decision> Decide(LoadedModel model, DecisionRequest request, CancellationToken token)
    {
        string evidence = request.Evidence, question = request.Question;
        switch (request.Model)
        {
            case "jevos-v4":
                var v4 = await Execute(V4.JevOsRequest.Run(evidence, question),
                    V4.JevOsRuntime.CreateJevOsInferenceSession(model, _runtime.Value), token);
                return new(v4.Binary!.Answer, v4.Binary.YesProbability);
            case "jevos-v4-q4":
                var q4 = await Execute(Q4.JevOsRequest.Run(evidence, question),
                    _int8 ? Q4.JevOsRuntime.CreateJevOsInt8InferenceSession(model, _runtime.Value)
                    : Q4.JevOsRuntime.CreateJevOsInferenceSession(model, _runtime.Value), token);
                return new(q4.Binary!.Answer, q4.Binary.YesProbability);
            case "jevos-v5":
                var v5 = await Execute(V5.JevOsRequest.Run(evidence, question),
                    V5.JevOsRuntime.CreateJevOsInferenceSession(model, _runtime.Value), token);
                return new(v5.Binary!.Answer, v5.Binary.YesProbability);
            default: throw new InvalidOperationException("Unknown decision adapter.");
        }
    }

    public async Task<Classification> Classify(LoadedModel model, ClassificationRequest request, CancellationToken token)
    {
        var options = request.Labels.Select(label => new DecisionOption(label)).ToArray();
        var work = DecisionWork.Run(Runtime.Models.Decision.DecisionRequest.Choose(
            request.Input, "Choose the best matching label.", options));
        var session = request.Model == "verdict-small"
            ? model.CreateVerdictSmallInferenceSession(_runtime.Value)
            : model.CreateWattFlashInferenceSession(_runtime.Value);
        var output = await Execute(work, session, token);
        var result = output.Result!.Answers.Single();
        return new(result.Label, result.Confidence);
    }

    private static async Task<TOutput> Execute<TInput, TOutput>(
        TInput request, InferenceSession<TInput, TOutput> session, CancellationToken token)
    {
        await using (session)
        {
            var result = await session.Submit(request, cancellationToken: token).Completion;
            return result.Status switch
            {
                InferenceTaskStatus.Completed => result.Output!,
                InferenceTaskStatus.Cancelled => throw new OperationCanceledException(token),
                _ => throw InferenceCompatibility.CreateException(result.Error)
            };
        }
    }

    public async ValueTask DisposeAsync()
    {
        await _admission.DisposeAsync();
        try { if (_runtime.IsValueCreated) await _runtime.Value.DisposeAsync(); }
        finally { _budget.CpuScheduler.Dispose(); }
    }
}
