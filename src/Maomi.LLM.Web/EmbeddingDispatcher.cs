using System.Diagnostics;
using System.Globalization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Embedding;

namespace Maomi.LLM.Web;

internal sealed record EmbeddingCapacity(int CpuLimit, int ActiveCompute, int PeakCompute, int Workers, int Running,
    int QueueLimit, int Queued, int QueueTimeoutMs, int BatchLimit, long Batches, long SubmittedVectors,
    long Rejected, long Expired, long ControlledBytes, long PeakControlledBytes, long ByteLimit);

internal sealed partial class EmbeddingDispatcher : IDisposable
{
    private readonly MemoryBudget _budget;
    private readonly int _queueLimit, _timeoutMs, _batchLimit, _projectionThreads, _longWorkers;
    private readonly bool _packed, _balance;
    private readonly int _jevBatchTokens;
    private readonly LinkedList<Job> _queue = new();
    private int _running, _longRunning, _bypasses;
    private long _rejected, _expired, _batches, _submitted;

    public int Workers { get; }

    public EmbeddingDispatcher(IConfiguration config)
    {
        int Read(string suffix, int fallback, int min, int max)
        {
            string name = "MAOMI_EMBEDDING_" + suffix;
            if (config[name] is not { } raw) return fallback;
            if (int.TryParse(raw, out int value) && value >= min && value <= max) return value;
            throw new InvalidOperationException($"{name} must be between {min} and {max}.");
        }

        int cpu = Read("CPU", Math.Min(4, Environment.ProcessorCount), 1, Environment.ProcessorCount);
        Workers = Read("WORKERS", 1, 1, cpu);
        _longWorkers = Read("LONG_WORKERS", Workers, 1, Workers);
        _projectionThreads = Read("BERT_THREADS", cpu, 1, cpu);
        _packed = Read("PACKED", 0, 0, 1) == 1;
        _balance = Read("BALANCE", 1, 0, 1) == 1;
        _queueLimit = Read("QUEUE", 32, 0, 4096);
        _timeoutMs = Read("QUEUE_MS", 5000, 1, 600000);
        _batchLimit = Read("BATCH", 8, 1, 8);
        _jevBatchTokens = Read("JEVEMBED_BATCH", 0, 0, 1) == 1 ? 512 : 0;
        // Two JevEmbed pools may retain one lease per worker each.
        _budget = new((long)Read("MEMORY_MIB", 12288, 64, 1048576) << 20, checked(3 * Workers), cpu);
    }

    public EmbeddingCapacity Snapshot()
    {
        var cpu = _budget.CpuScheduler;
        lock (_queue)
            return new(cpu.MaxConcurrency, cpu.ActiveCompute, cpu.HighWaterCompute, Workers, _running,
                _queueLimit, _queue.Count, _timeoutMs, _batchLimit, Interlocked.Read(ref _batches),
                Interlocked.Read(ref _submitted), Interlocked.Read(ref _rejected), Interlocked.Read(ref _expired),
                _budget.ReservedBytes, _budget.HighWaterBytes, _budget.CapacityBytes);
    }

    private sealed class Job(EmbedRequest request, CancellationToken client, CancellationToken generation,
        SemaphoreSlim gate, int batchTokens, Func<string[], CancellationToken, Task<IReadOnlyList<EmbeddingResult>>> execute)
    {
        internal readonly EmbedRequest Request = request;
        internal readonly SemaphoreSlim Gate = gate;
        internal readonly CancellationToken Client = client, Generation = generation;
        internal readonly Func<string[], CancellationToken, Task<IReadOnlyList<EmbeddingResult>>> Execute = execute;
        internal readonly int Limit = batchTokens;
        internal readonly long Start = Stopwatch.GetTimestamp();
        internal readonly TaskCompletionSource<IResult> Completion = new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal MemoryReservation? Reservation;
        internal CancellationToken Deadline;
        internal readonly int Cost = TokenBound(request, batchTokens);
        internal bool Short => Cost <= 128;
        internal double Elapsed => Stopwatch.GetElapsedTime(Start).TotalMilliseconds;
        internal double? QueueMs;
        internal long BatchId;
        internal int BatchSize, BatchTokens, Tokens;
        internal bool Truncated;
    }

    // WordPiece emits at most one token per ordinary ASCII or Han character.
    // Allow four scalars per other UTF-16 unit for canonical decomposition.
    // Non-batched families use text length only as a scheduling hint.
    private static int TokenBound(EmbedRequest request, int limit)
    {
        string text = request.Input;
        if (limit == 0) return text.Length;
        // Byte BPE includes whitespace. Estimate from the original UTF-8 plus EOS.
        // The session enforces the exact post-normalization limits per text and batch.
        if (EmbeddingHost.IsJevEmbed(request.Model))
            return text.Length > 127 ? limit : System.Text.Encoding.UTF8.GetByteCount(text) + 1;
        int n = 2;
        foreach (char ch in text)
        {
            if (ch is ' ' or '\r' or '\n' or '\t') continue;
            n += char.IsAscii(ch) || ch is >= '\u4e00' and <= '\u9fff' ? 1 : 4;
            if (n >= limit) return limit;
        }
        return n;
    }

    public async Task<IResult> Run(EmbedRequest request, HttpContext context, CancellationToken generation,
        SemaphoreSlim gate, int batchTokens, Func<string[], CancellationToken, Task<IReadOnlyList<EmbeddingResult>>> execute)
    {
        var client = context.RequestAborted;
        var job = new Job(request, client, generation, gate, batchTokens, execute);
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(client, generation);
        job.Deadline = deadline.Token;
        deadline.CancelAfter(_timeoutMs);
        LinkedListNode<Job>? node = null;
        bool direct = false;
        lock (_queue)
        {
            if (client.IsCancellationRequested || generation.IsCancellationRequested) Expire(job);
            else if (_running >= Workers && _queue.Count >= _queueLimit) Reject(job);
            else
            {
                try
                {
                    // Retained UTF-16 text plus an allowance for queue metadata.
                    job.Reservation = _budget.Reserve(1024L + 2L * request.Input.Length);
                    // Core submits to dedicated workers. Start it outside this lock without
                    // a thread-pool hop. JevEmbed runs synchronously and stays off this path.
                    if (_running < Workers && _queue.Count == 0 &&
                        request.Model is not ("jevembed-kalm-mini" or "jevembed-qwen3-0.6b"))
                    {
                        Claim(job);
                        _bypasses = 0;
                        direct = true;
                    }
                    else
                    {
                        node = _queue.AddLast(job);
                        Dispatch();
                    }
                }
                catch (EngineException ex) when (ex.Code == EngineError.BudgetExceeded) { Reject(job); }
            }
        }

        if (direct) _ = Execute(job);
        using var registration = node is null ? default : deadline.Token.Register(() =>
        {
            lock (_queue)
            {
                if (node?.List is null) return;
                _queue.Remove(node);
                Expire(job);
            }
        });
        // Observe the queue's cancellation callback before disposing its registration.
        // An independent WaitAsync(client) could win that race and strand the node.
        var response = await job.Completion.Task;
        var headers = context.Response.Headers;
        if (response is IStatusCodeHttpResult { StatusCode: 429 }) headers.RetryAfter = "1";
        headers["X-Maomi-Queue-Ms"] = (job.QueueMs ?? job.Elapsed).ToString("F3", CultureInfo.InvariantCulture);
        headers["X-Maomi-Batch-Size"] = job.BatchSize.ToString(CultureInfo.InvariantCulture);
        if (job.Tokens != 0)
        {
            headers["X-Maomi-Batch-Id"] = job.BatchId.ToString(CultureInfo.InvariantCulture);
            headers["X-Maomi-Batch-Tokens"] = job.BatchTokens.ToString(CultureInfo.InvariantCulture);
            headers["X-Maomi-Tokens"] = job.Tokens.ToString(CultureInfo.InvariantCulture);
            headers["X-Maomi-Truncated"] = job.Truncated ? "1" : "0";
        }
        return response;
    }

    private void Reject(Job job)
    {
        Interlocked.Increment(ref _rejected);
        job.Reservation?.Dispose();
        job.Completion.TrySetResult(Results.StatusCode(StatusCodes.Status429TooManyRequests));
    }

    private void Expire(Job job)
    {
        job.Reservation?.Dispose();
        if (job.Client.IsCancellationRequested) job.Completion.TrySetCanceled(job.Client);
        else if (job.Generation.IsCancellationRequested) job.Completion.TrySetResult(Results.Conflict());
        else
        {
            Interlocked.Increment(ref _expired);
            job.Completion.TrySetResult(Results.StatusCode(StatusCodes.Status504GatewayTimeout));
        }
    }

    private bool Stale(Job job) =>
        job.Generation.IsCancellationRequested || job.Client.IsCancellationRequested || job.Elapsed >= _timeoutMs;

    private void Claim(Job job)
    {
        _running++;
        if (!job.Short) _longRunning++;
    }

    // Soft limit only while both kinds of work are waiting. Never park a worker
    // for a potential future query. The extra passes have both age and count bounds.
    private bool CanBypass(Job head) => _bypasses < 3 ||
        (_longRunning >= _longWorkers && _bypasses < 12 &&
         head.Elapsed < Math.Min(200, _timeoutMs * .25));

    // Called under the queue lock. Keep FIFO order within each size class.
    private void Dispatch()
    {
        while (_running < Workers && _queue.First is { } head)
        {
            var next = head;
            if (!head.Value.Short && CanBypass(head.Value))
                for (var node = head.Next; node != null; node = node.Next)
                    if (node.Value.Short) { next = node; break; }
            _queue.Remove(next);
            var job = next.Value;
            if (Stale(job)) { Expire(job); continue; }
            _bypasses = next == head ? 0 : _bypasses + 1;
            Claim(job);
            _ = Task.Run(() => Execute(job));
        }
    }

    private void Collect(Job first, List<Job> jobs)
    {
        if (_batchLimit == 1 || first.Limit == 0 || !first.Short) return;
        int tokens = first.Cost, attention = tokens * tokens;
        lock (_queue)
        {
            // Divide a burst across the worker slots. With eight requests and four
            // workers a finishing worker should not consume all four waiting rows.
            int limit = _balance && Workers > 1
                ? Math.Min(_batchLimit, Math.Max(2, (_queue.Count + Workers) / Workers))
                : _batchLimit;
            for (var node = _queue.First; node != null && jobs.Count < limit;)
            {
                var current = node;
                node = current.Next;
                var job = current.Value;
                if (job.Generation != first.Generation || job.Gate != first.Gate || !job.Short ||
                    job.Request.Model != first.Request.Model) continue;
                if (Stale(job))
                {
                    _queue.Remove(current);
                    Expire(job);
                    continue;
                }
                if (tokens + job.Cost > first.Limit || attention + job.Cost * job.Cost > 32768) continue;
                _queue.Remove(current);
                jobs.Add(job);
                tokens += job.Cost;
                attention += job.Cost * job.Cost;
            }
        }
    }

    private async Task Execute(Job first)
    {
        var jobs = new List<Job>(_batchLimit) { first };
        bool leased = false;
        try
        {
            await first.Gate.WaitAsync(first.Deadline);
            leased = true;
            if (Stale(first)) { Expire(first); return; }
            Collect(first, jobs);
            long batchId = Interlocked.Increment(ref _batches);
            Interlocked.Add(ref _submitted, jobs.Count);
            using var stop = CancellationTokenSource.CreateLinkedTokenSource(first.Generation);
            var registrations = new CancellationTokenRegistration[jobs.Count];
            try
            {
                int remaining = jobs.Count;
                var inputs = new string[jobs.Count];
                for (int i = 0; i < jobs.Count; i++)
                {
                    var job = jobs[i];
                    inputs[i] = job.Request.Input;
                    job.BatchSize = jobs.Count;
                    job.BatchId = batchId;
                    job.QueueMs = job.Elapsed;
                    registrations[i] = job.Client.Register(() =>
                    {
                        job.Completion.TrySetCanceled(job.Client);
                        if (Interlocked.Decrement(ref remaining) == 0) stop.Cancel();
                    });
                }
                var results = await first.Execute(inputs, stop.Token);
                if (results.Count != jobs.Count)
                    throw new InvalidOperationException("Embedding result count does not match the batch.");
                int tokens = results.Sum(result => result.TokenCount);
                for (int i = 0; i < jobs.Count; i++)
                {
                    var job = jobs[i];
                    var result = results[i];
                    job.BatchTokens = tokens;
                    job.Tokens = result.TokenCount;
                    job.Truncated = result.Truncated;
                    job.Completion.TrySetResult(Results.Ok(new Embedding(job.Request.Model, result.Vector.ToArray())));
                }
            }
            finally { foreach (var registration in registrations) registration.Dispose(); }
        }
        catch (OperationCanceledException) when ((!leased && first.Deadline.IsCancellationRequested) || first.Generation.IsCancellationRequested || jobs.All(j => j.Client.IsCancellationRequested))
        {
            foreach (var job in jobs) Expire(job);
        }
        catch (EngineException error) when (error.Code == EngineError.BudgetExceeded)
        {
            foreach (var job in jobs) Reject(job);
        }
        catch (Exception error)
        {
            foreach (var job in jobs) job.Completion.TrySetException(error);
        }
        finally
        {
            foreach (var job in jobs) job.Reservation?.Dispose();
            if (leased) first.Gate.Release();
            lock (_queue)
            {
                _running--;
                if (!first.Short) _longRunning--;
                Dispatch();
            }
        }
    }

    public void Dispose() => _budget.CpuScheduler.Dispose();
}
