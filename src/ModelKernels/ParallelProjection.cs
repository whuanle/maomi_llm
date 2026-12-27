using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models;

// Only the owner touches the inference context, transaction and tensor lease.
// Workers read immutable inputs and write disjoint columns before the borrow ends.
internal abstract class ParallelProjection(CpuScheduler scheduler, int threads,
    Func<IThreadPoolWorkItem, bool>? queueOverride = null, bool shortJoin = false)
    : SpareCpuWork(scheduler, threads, queueOverride, shortJoin)
{
    private CancellationToken _token;
    private nint _weights, _input, _output;
    private int _rowBytes, _width, _rows, _columns, _end, _chunk, _next;

    // Column partitions retain the full destination row stride. The family
    // selects the weight encoding, numerical policy and supported shapes.
    protected abstract void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct);

    protected bool TryRun(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int rowBytes, CancellationToken ct, int minimumMacs = 4 * 1024 * 1024)
    {
        if (rows <= 0 || input.Length % rows != 0 || output.Length % rows != 0 || rowBytes <= 0)
            return false;
        int width = input.Length / rows, columns = output.Length / rows;
        if (columns < 64 || weights.Length != (long)rowBytes * columns ||
            (long)input.Length * columns < minimumMacs) return false;
        int degree = AvailableWorkers;
        if (degree <= 1) return false;
        if (input.Overlaps(output) || weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Aliased projection buffers.");

        ct.ThrowIfCancellationRequested();
        Run(weights, input, output, rows, width, columns, rowBytes, degree, ct);
        // For unaligned vocabularies, recompute the last complete vector
        // only after all shards have joined, so overlapping stores cannot race.
        if (columns % 4 != 0)
            ProjectColumns(weights[^(4 * rowBytes)..], input, output[(columns - 4)..], rows, columns, 4, ct);
        return true;
    }

    private unsafe void Run(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int width, int columns, int rowBytes, int degree, CancellationToken ct)
    {
        Enter();
        fixed (byte* w = weights)
        fixed (float* x = input, y = output)
        {
            _weights = (nint)w;
            _input = (nint)x;
            _output = (nint)y;
            _token = ct;
            _rows = rows;
            _rowBytes = rowBytes;
            _width = width;
            _columns = columns;
            _end = columns & ~3;
            _chunk = Math.Clamp(_end / degree / 8 & ~15, 16, 512);
            _next = 0;
            try { RunWorkers(degree); }
            finally
            {
                _weights = _input = _output = 0;
                _token = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    protected override unsafe void Drain()
    {
        while (!Failed)
        {
            int col = Interlocked.Add(ref _next, _chunk) - _chunk;
            if (col >= _end) return;
            int count = Math.Min(_chunk, _end - col);
            ProjectColumns(
                new ReadOnlySpan<byte>((byte*)_weights + col * _rowBytes, count * _rowBytes),
                new ReadOnlySpan<float>((float*)_input, _rows * _width),
                new Span<float>((float*)_output + col, _rows * _columns - col),
                _rows, _columns, count, _token);
        }
    }
}

// A single synchronous borrow can dispatch either a projection or model-specific
// attention work. Callers pin their own buffers until RunWorkers returns or throws.
internal abstract class SpareCpuWork : IThreadPoolWorkItem
{
    // A dispatcher belongs to a single inference operation. Queue entries only
    // request a chance to help. They never own a particular range or tensor.
    private readonly CpuScheduler _scheduler;
    private readonly int _threads;
    private readonly Action _drain;
    private readonly Func<IThreadPoolWorkItem, bool>? _queueOverride;
    private readonly bool _shortJoin;
    private int _busy, _pending, _slots;
    private ExceptionDispatchInfo? _failure;
    protected SpareCpuWork(CpuScheduler scheduler, int threads,
        Func<IThreadPoolWorkItem, bool>? queueOverride = null, bool shortJoin = false)
    {
        _scheduler = scheduler;
        _threads = threads;
        _drain = Drain;
        _queueOverride = queueOverride;
        _shortJoin = shortJoin && queueOverride != null;
    }

    protected int AvailableWorkers => _scheduler.IsExecutingOnCurrentThread
        ? Math.Min(_threads, _scheduler.MaxConcurrency - _scheduler.ActiveCompute + 1) : 1;
    protected bool Failed => Volatile.Read(ref _failure) is not null;
    protected abstract void Drain();

    protected void Enter()
    {
        if (Interlocked.Exchange(ref _busy, 1) != 0)
            throw new InvalidOperationException("Concurrent use of a request's CPU dispatcher.");
    }

    protected void Exit() => Volatile.Write(ref _busy, 0);

    protected void RunWorkers(int degree)
    {
        int helpers = degree - 1;
        Volatile.Write(ref _slots, helpers);
        ExceptionDispatchInfo? failure;
        try
        {
            // Outstanding callbacks are bounded even if the pool is starved.
            // The owner can finish every chunk without another thread.
            for (int i = Volatile.Read(ref _pending); i < helpers; i++)
            {
                if (!QueueHelper()) break;
            }
            Drain();
        }
        finally
        {
            // One atomic subtraction closes admission. A negative value is
            // the negated number of borrowers still inside this fixed scope.
            // Never wait for pending callbacks that have not acquired a slot.
            Interlocked.Add(ref _slots, -helpers);
            // A short final chunk often completes before a full spin and a
            // scheduler yield. Check for the last borrower more frequently.
            if (_shortJoin)
            {
                for (int i = 0; i < 64 && Volatile.Read(ref _slots) != 0; i++)
                    Thread.SpinWait(4);
            }
            while (Volatile.Read(ref _slots) != 0)
            {
                Thread.SpinWait(64);
                Thread.Yield();
            }
            failure = _failure;
            _failure = null;
        }
        failure?.Throw();
    }

    private bool QueueHelper()
    {
        Interlocked.Increment(ref _pending);
        bool queued = false;
        try
        {
            queued = _queueOverride?.Invoke(this) ?? ThreadPool.UnsafeQueueUserWorkItem(this, preferLocal: false);
            return queued;
        }
        finally
        {
            if (!queued) Interlocked.Decrement(ref _pending);
        }
    }

    void IThreadPoolWorkItem.Execute()
    {
        // A delayed callback may only join a currently open projection. Read
        // no borrowed state until the successful acquire, release after the
        // CPU permit has been returned, including on failure or cancellation.
        int slots = Volatile.Read(ref _slots);
        while (slots > 0)
        {
            int observed = Interlocked.CompareExchange(ref _slots, slots - 1, slots);
            if (observed == slots)
            {
                try { _scheduler.TryExecuteSpare(_drain); }
                catch (Exception error)
                {
                    Interlocked.CompareExchange(ref _failure, ExceptionDispatchInfo.Capture(error), null);
                }
                finally
                {
                    Interlocked.Decrement(ref _pending);
                    Interlocked.Increment(ref _slots);
                }
                return;
            }
            slots = observed;
        }
        Interlocked.Decrement(ref _pending);
    }
}
