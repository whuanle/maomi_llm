using System.Runtime.ExceptionServices;

namespace Maomi.LLM.Runtime.Execution;

/// <summary>Synchronous state callback. Ref-struct state and its borrowed spans cannot escape this call.</summary>
#if NET9_0_OR_GREATER
public delegate void CpuWork<T>(T state, CancellationToken cancellationToken) where T : allows ref struct;
#else
public delegate void CpuWork<T>(T state, CancellationToken cancellationToken);
#endif

/// <summary>A shared bounded compute budget. No owned worker threads. Every caller, including serial work,
/// takes one permit. Nested same-thread work borrows its existing permit and runs serially.
/// Dispose closes admission and drains active callbacks. Do not Dispose from an active callback.</summary>
public sealed class CpuScheduler : IDisposable
{
    private readonly object _gate = new();
    private readonly int[] _threads;
    private readonly int[] _depths;
    private readonly Action? _beforeParallelLaunch;
    private readonly Action<int>? _beforePartitionAdmission;
    private bool _closing;
    private int _active, _highWater, _parallelOperations;
    // The node identity is the ticket. Reuse nodes up to the observed queue
    // peak without holding callbacks, threads, or cancellation sources.
    private readonly LinkedList<ManualResetEventSlim> _waiting = new();
    private readonly LinkedList<ManualResetEventSlim> _spare = new();
    public CpuScheduler(int maxConcurrency = 1, int maxQueuedOperations = 128)
        : this(maxConcurrency, maxQueuedOperations, null) { }
    // Deterministic test checkpoint after operation admission, before creating any CTS/task/worker.
    internal CpuScheduler(int maxConcurrency, int maxQueuedOperations, Action? beforeParallelLaunch, Action<int>? beforePartitionAdmission = null)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(maxConcurrency, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(maxQueuedOperations);
        MaxConcurrency = maxConcurrency; MaxQueuedOperations = maxQueuedOperations;
        _threads = new int[maxConcurrency]; _depths = new int[maxConcurrency];
        _beforeParallelLaunch = beforeParallelLaunch;
        _beforePartitionAdmission = beforePartitionAdmission;
    }
    public int MaxConcurrency { get; }
    public int MaxQueuedOperations { get; }
    public int ActiveCompute { get { lock (_gate) return _active; } }
    public int QueuedOperations { get { lock (_gate) return _waiting.Count; } }
    /// <summary>Partition operations admitted but not yet fully joined, including not-yet-started ThreadPool work.</summary>
    public int ParallelOperations { get { lock (_gate) return _parallelOperations; } }
    public int HighWaterCompute { get { lock (_gate) return _highWater; } }
    public bool IsClosing { get { lock (_gate) return _closing; } }
    /// <summary>True when the current thread owns a synchronous permit. A blocking bridge must not
    /// wait for work on another thread using the same scheduler while holding this permit.</summary>
    public bool IsExecutingOnCurrentThread { get { lock (_gate) return FindThread() >= 0; } }
    /// <summary>Run optional work with a spare permit. Never queues, borrows a nested
    /// permit or overtakes a waiter. False means the caller must cover the work.</summary>
    public bool TryExecuteSpare(Action action)
    {
        ArgumentNullException.ThrowIfNull(action);
        int slot;
        lock (_gate)
        {
            if (_closing || _waiting.Count != 0 || _active == MaxConcurrency || FindThread() >= 0)
                return false;
            slot = Claim();
        }
        try { action(); return true; }
        finally { Exit(slot); }
    }

    public void Execute(Action<CancellationToken> action, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(action); int slot = Enter(cancellationToken);
        try { cancellationToken.ThrowIfCancellationRequested(); action(cancellationToken); }
        finally { Exit(slot); }
    }
    public void Execute<T>(T state, CpuWork<T> action, CancellationToken cancellationToken = default)
#if NET9_0_OR_GREATER
        where T : allows ref struct
#endif
    {
        ArgumentNullException.ThrowIfNull(action); int slot = Enter(cancellationToken);
        try { cancellationToken.ThrowIfCancellationRequested(); action(state, cancellationToken); }
        finally { Exit(slot); }
    }
    /// <summary>Managed capture only: all partitions are joined before return, including cancellation/failure.
    /// Ranges are half-open and disjoint. Keep arrays/Memory alive until return. Span/mapped callbacks remain synchronous.
    /// Nested calls run as one serial range so they cannot deadlock waiting for their own permits.</summary>
    public void ParallelFor(int count, int partitions, Action<int, int, CancellationToken> action, CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count); ArgumentOutOfRangeException.ThrowIfLessThan(partitions, 1); ArgumentNullException.ThrowIfNull(action);
        cancellationToken.ThrowIfCancellationRequested();
        int workers = Math.Min(count, Math.Min(partitions, MaxConcurrency));
        lock (_gate) { if (FindThread() >= 0) workers = Math.Min(count, 1); }
        if (workers <= 1) { Execute(token => { if (count > 0) action(0, count, token); }, cancellationToken); return; }
        lock (_gate)
        {
            if (_closing) throw Closed();
            // Admission precedes tasks/CTS allocation. Bound outstanding operations as well as active/blocked
            // callbacks, so floods cannot build an unbounded hidden ThreadPool queue before Enter executes.
            if (_parallelOperations >= (long)MaxConcurrency + MaxQueuedOperations) throw new EngineException(EngineError.BudgetExceeded, "Shared partition-operation admission is full.", "cpu.partitions");
            _parallelOperations++;
        }
        try { _beforeParallelLaunch?.Invoke(); RunPartitions(count, workers, action, cancellationToken); }
        finally { lock (_gate) { _parallelOperations--; Monitor.PulseAll(_gate); } }
    }
    private void RunPartitions(int count, int workers, Action<int, int, CancellationToken> action, CancellationToken cancellationToken)
    {
        // Allocation is bounded by MaxConcurrency; never make one task per element.
        using CancellationTokenSource stop = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        Task[] tasks = new Task[workers - 1]; ExceptionDispatchInfo? failure = null; object failureGate = new(); int launched = 0;
        try
        {
            for (int i = 1; i < workers; i++)
            {
                int index = i;
                Task task = Task.Run(() => RunRange(index), CancellationToken.None);
                tasks[launched++] = task;
            }
            RunRange(0);
        }
        catch (Exception error) { RecordFailure(error); stop.Cancel(); }
        finally
        {
            // A cancel never returns while another callback may still read caller-owned storage.
            for (int i = 0; i < launched; i++) try { tasks[i].GetAwaiter().GetResult(); } catch (Exception error) { RecordFailure(error); }
        }
        if (failure?.SourceException is OperationCanceledException) cancellationToken.ThrowIfCancellationRequested();
        failure?.Throw(); cancellationToken.ThrowIfCancellationRequested();
        void RecordFailure(Exception error)
        {
            lock (failureGate)
                if (failure is null || (failure.SourceException is OperationCanceledException && error is not OperationCanceledException)) failure = ExceptionDispatchInfo.Capture(error);
        }
        void RunRange(int index)
        {
            int slot = -1;
            try { _beforePartitionAdmission?.Invoke(index); slot = Enter(stop.Token); stop.Token.ThrowIfCancellationRequested(); action((int)((long)count * index / workers), (int)((long)count * (index + 1) / workers), stop.Token); }
            catch (Exception error) { RecordFailure(error); stop.Cancel(); throw; }
            finally { if (slot >= 0) Exit(slot); }
        }
    }
    // Private/internal structured admission allows the synchronous mapped execution path to avoid a heap closure/lease.
    // These methods never escape a permit token to public code.
#if NET8_0
    internal delegate void SpanWork<T>(Span<T> state, CancellationToken token);
    internal void Execute<T>(Span<T> state, SpanWork<T> action, CancellationToken token = default)
    {
        ArgumentNullException.ThrowIfNull(action);
        using var permit = Acquire(token);
        token.ThrowIfCancellationRequested();
        action(state, token);
    }

    internal readonly ref struct Permit(CpuScheduler owner, int slot)
    {
        public void Dispose() => owner.Exit(slot);
    }
    internal Permit Acquire(CancellationToken token) => new(this, Enter(token));
#endif
    internal int Enter(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        LinkedListNode<ManualResetEventSlim> ticket;
        lock (_gate)
        {
            int nested = FindThread();
            if (nested >= 0) { _depths[nested] = checked(_depths[nested] + 1); return nested; }
            if (_closing) throw Closed();
            // Each signalled waiter owns a reservation until it claims or cancels.
            if (MaxConcurrency - _active > _waiting.Count) return Claim();
            if (_waiting.Count >= MaxQueuedOperations)
                throw new EngineException(EngineError.BudgetExceeded, "Shared compute admission queue is full.", "cpu.queue");
            if (_spare.First is { } spare)
            {
                _spare.RemoveFirst();
                ticket = spare;
                ticket.Value.Reset();
            }
            else ticket = new(new ManualResetEventSlim(false, 0));
            _waiting.AddLast(ticket);
        }

        try
        {
            ticket.Value.Wait(cancellationToken);
            lock (_gate)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (_closing) throw Closed();
                int slot = Claim();
                Recycle(ticket);
                return slot;
            }
        }
        catch
        {
            lock (_gate)
            {
                Recycle(ticket);
                // Hand a cancelled reservation to the next waiter.
                if (_closing) Monitor.PulseAll(_gate);
                else SignalAvailable();
            }
            throw;
        }
    }

    private void Recycle(LinkedListNode<ManualResetEventSlim> ticket)
    {
        _waiting.Remove(ticket);
        _spare.AddFirst(ticket);
    }

    private void SignalAvailable()
    {
        // Reserve in FIFO order. Multiple simultaneous releases can wake
        // independent callers without making the whole queue contend for _gate.
        int available = MaxConcurrency - _active;
        for (var node = _waiting.First; node != null && available > 0; node = node.Next, available--)
            if (!node.Value.IsSet) node.Value.Set();
    }

    private int FindThread() { int thread = Environment.CurrentManagedThreadId; for (int i = 0; i < _threads.Length; i++) if (_threads[i] == thread) return i; return -1; }
    private int Claim()
    {
        int index = Array.IndexOf(_threads, 0); _threads[index] = Environment.CurrentManagedThreadId; _depths[index] = 1;
        _active++; _highWater = Math.Max(_highWater, _active); return index;
    }
    internal void Exit(int slot)
    {
        lock (_gate)
        {
            if ((uint)slot >= (uint)_threads.Length || _threads[slot] != Environment.CurrentManagedThreadId || _depths[slot] <= 0) throw new InvalidOperationException("Compute permit ownership mismatch.");
            if (--_depths[slot] == 0)
            {
                _threads[slot] = 0;
                _active--;
                if (_closing) Monitor.PulseAll(_gate);
                else SignalAvailable();
            }
        }
    }
    public void Dispose()
    {
        lock (_gate)
        {
            if (FindThread() >= 0) throw new InvalidOperationException("Cannot dispose a scheduler from its active callback.");
            _closing = true;
            foreach (var waiter in _waiting) waiter.Set();
            while (_active != 0 || _waiting.Count != 0 || _parallelOperations != 0) Monitor.Wait(_gate);
            foreach (var waiter in _spare) waiter.Dispose();
            _spare.Clear();
        }
    }
    private static EngineException Closed() => new(EngineError.Disposed, "CPU scheduler is closed; compute admission is refused.", "cpu");
}

