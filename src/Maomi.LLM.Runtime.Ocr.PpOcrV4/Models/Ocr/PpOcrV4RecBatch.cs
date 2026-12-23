using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

/// <summary>Reads one line synchronously. Its pixel storage must remain valid and unchanged
/// until recognition of that line finishes. Several indices may be read concurrently.</summary>
public delegate ImageView PpOcrV4LineReader(int index, CancellationToken cancellationToken);

/// <summary>Reusable synchronous line recognizer. One exclusive session per worker,
/// one shared model, and at most one active batch per instance.</summary>
public sealed class PpOcrV4RecBatch : IDisposable
{
    private readonly CpuScheduler _scheduler;
    private readonly PpOcrV4RecSession[] _sessions;
    private readonly object _gate = new();
    private bool _running, _closing;

    internal PpOcrV4RecBatch(LoadedModel model, int workers, CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(model);
        _scheduler = model.CpuScheduler;
        if (workers < 1 || workers > _scheduler.MaxConcurrency)
            throw new ArgumentOutOfRangeException(nameof(workers), "Worker count must fit the shared CPU budget.");
        ct.ThrowIfCancellationRequested();
        _sessions = new PpOcrV4RecSession[workers];
        int created = 0;
        try
        {
            for (; created < workers; created++)
                _sessions[created] = PpOcrV4RecSession.Create(model, ct: ct);
        }
        catch
        {
            while (created > 0) _sessions[--created].Dispose();
            throw;
        }
    }

    public int WorkerCount => _sessions.Length;

    /// <summary>Recognizes caller-owned snapshots in input order. Do not change the
    /// snapshot array until the call returns.</summary>
    public OcrRecResult[] Run(ReadOnlyMemory<PpOcrV4ImageSnapshot> images,
        CancellationToken cancellationToken = default)
        => Run(images.Length, (index, _) => (images.Span[index] ??
            throw new ArgumentException("Missing line snapshot.", nameof(images))).View, cancellationToken);

    /// <summary>Reads lines on demand and returns results in input order.
    /// Failure or cancellation joins all workers before unwinding.</summary>
    public OcrRecResult[] Run(int count, PpOcrV4LineReader read, CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        ArgumentNullException.ThrowIfNull(read);
        cancellationToken.ThrowIfCancellationRequested();
        var results = new OcrRecResult[count];
        ForEach(count, read, (index, result) => results[index] = result, cancellationToken);
        return results;
    }

    /// <summary>Delivers completed lines concurrently, in completion order. Both callbacks
    /// run under CPU admission and must not block on other work using that budget.
    /// Results already delivered remain visible if a later line fails.</summary>
    public void ForEach(int count, PpOcrV4LineReader read, Action<int, OcrRecResult> completed,
        CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        ArgumentNullException.ThrowIfNull(read);
        ArgumentNullException.ThrowIfNull(completed);
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_closing, this);
            if (_running) throw new EngineException(EngineError.SessionBusy, "Another batch is running.", "ocr.batch");
            _running = true;
        }
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (count == 0) return;
            int workers = Math.Min(count, WorkerCount);
            long next = -1;
            // ParallelFor owns all permits and joins all partitions. A nested call
            // gets one range and drains the same queue with its first session.
            _scheduler.ParallelFor(workers, workers, (start, _, token) =>
            {
                var session = _sessions[start];
                while (true)
                {
                    token.ThrowIfCancellationRequested();
                    long index = Interlocked.Increment(ref next);
                    if (index >= count) return;
                    var image = read((int)index, token);
                    var result = session.Run(in image, token);
                    completed((int)index, result);
                }
            }, cancellationToken);
        }
        finally
        {
            lock (_gate)
            {
                _running = false;
                if (_closing) Release();
                Monitor.PulseAll(_gate);
            }
        }
    }

    /// <summary>Closes admission and drains the active batch. Disposal from a scheduler
    /// callback defers resource release until all workers have returned.</summary>
    public void Dispose()
    {
        lock (_gate)
        {
            if (!_closing)
            {
                _closing = true;
                if (!_running) Release();
            }
            if (_running && _scheduler.IsExecutingOnCurrentThread) return;
            while (_running) Monitor.Wait(_gate);
        }
    }

    private void Release()
    {
        foreach (var session in _sessions) session.Dispose();
    }
}
