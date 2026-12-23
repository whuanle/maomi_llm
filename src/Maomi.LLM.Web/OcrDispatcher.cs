using System.Diagnostics;
using System.Globalization;
using System.Threading.RateLimiting;

namespace Maomi.LLM.Web;

// PP-OCR public sessions are exclusive. Wait for the model before reserving
// CPU so a long queue for one recognizer cannot park the other models' cores.
internal sealed class OcrDispatcher : IDisposable
{
    private readonly int _cores = Math.Min(4, Environment.ProcessorCount);
    private readonly int _capacity;
    private readonly int _timeoutMs;
    private readonly ConcurrencyLimiter _cpu;
    private int _waiting;
    internal int TinySessions { get; }
    internal bool ReuseTinyRgb { get; }

    public OcrDispatcher(IConfiguration config)
    {
        int Read(string name, int fallback, int min, int max)
        {
            if (config[name] is not string text) return fallback;
            if (int.TryParse(text, out var value) && value >= min && value <= max) return value;
            throw new InvalidOperationException($"{name} must be between {min} and {max}.");
        }

        ReuseTinyRgb = Read("MAOMI_OCR_TINY_REUSE_RGB", 0, 0, 1) == 1;
        TinySessions = Math.Min(_cores, Read("MAOMI_OCR_TINY_SESSIONS", _cores, 1, 4));
        _capacity = Read("MAOMI_OCR_QUEUE", 32, 0, 256);
        _timeoutMs = Read("MAOMI_OCR_QUEUE_MS", 5000, 1, 600000);
        _cpu = new(new()
        {
            PermitLimit = _cores,
            QueueLimit = _capacity * _cores,
            QueueProcessingOrder = QueueProcessingOrder.OldestFirst
        });
    }

    public async Task<IResult> Run(HttpContext context, SemaphoreSlim model, CancellationToken unloaded,
        bool parallelDetector, Func<IResult> execute, Func<IResult>? useSpareCores = null)
    {
        // V6Profile.CreateLoader allows up to four threads for a detector,
        // while v5/v6 line sessions use one. Count both within one budget.
        int cost = parallelDetector ? _cores : 1;
        var ct = context.RequestAborted;
        long start = Stopwatch.GetTimestamp();
        bool locked = false, waiting = false;
        RateLimitLease? lease = null;
        double Elapsed() => Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        try
        {
            try
            {
                locked = model.Wait(0, ct);
                if (locked) lease = _cpu.AttemptAcquire(cost);
                if (lease is not { IsAcquired: true })
                {
                    waiting = true;
                    if (Interlocked.Increment(ref _waiting) > _capacity)
                        return Results.StatusCode(StatusCodes.Status429TooManyRequests);

                    using var stop = CancellationTokenSource.CreateLinkedTokenSource(ct, unloaded);
                    stop.CancelAfter(_timeoutMs);
                    if (!locked)
                    {
                        await model.WaitAsync(stop.Token);
                        locked = true;
                    }
                    lease?.Dispose();
                    lease = await _cpu.AcquireAsync(cost, stop.Token);
                    Interlocked.Decrement(ref _waiting);
                    waiting = false;
                }
            }
            catch (OperationCanceledException) when (!ct.IsCancellationRequested)
            {
                return unloaded.IsCancellationRequested ? Results.Conflict() :
                    Results.StatusCode(StatusCodes.Status504GatewayTimeout);
            }
            finally
            {
                context.Response.Headers["X-Maomi-Queue-Ms"] = Elapsed().ToString("F3", CultureInfo.InvariantCulture);
            }
            ct.ThrowIfCancellationRequested();
            if (unloaded.IsCancellationRequested) return Results.Conflict();
            if (!lease.IsAcquired) return Results.StatusCode(StatusCodes.Status429TooManyRequests);
            // Timer callbacks may run late under load.
            if (Elapsed() >= _timeoutMs) return Results.StatusCode(StatusCodes.Status504GatewayTimeout);
            // A solitary page can borrow all remaining permits, without queuing
            // for a larger allocation or jumping ahead of waiting recognizers.
            if (useSpareCores != null && cost == 1 && _cores > 1 && Volatile.Read(ref _waiting) == 0)
            {
                using var extra = _cpu.AttemptAcquire(_cores - 1);
                if (extra.IsAcquired) return useSpareCores();
            }
            return execute();
        }
        finally
        {
            if (waiting) Interlocked.Decrement(ref _waiting);
            lease?.Dispose();
            if (locked) model.Release();
        }
    }

    public void Dispose() => _cpu.Dispose();
}
