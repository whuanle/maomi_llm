// Experiment only. Compiled into an isolated copy of the runtime.
namespace Maomi.LLM.Runtime.Execution;

public delegate void SlicedWork<T>(T state, CpuScheduler.Slice slice, CancellationToken ct)
    where T : allows ref struct;

public sealed partial class CpuScheduler
{
    private int _handoffs;
    public int Handoffs => Volatile.Read(ref _handoffs);

    public void ExecuteSliced<T>(T state, SlicedWork<T> action, CancellationToken ct = default)
        where T : allows ref struct
    {
        int slot = Enter(ct);
        try
        {
            ct.ThrowIfCancellationRequested();
            action(state, new Slice(this, ref slot), ct);
        }
        finally { if (slot >= 0) Exit(slot); }
    }

    public readonly ref struct Slice
    {
        private readonly CpuScheduler? _scheduler;
        private readonly ref int _slot;
        internal Slice(CpuScheduler scheduler, ref int slot)
        {
            _scheduler = scheduler;
            _slot = ref slot;
        }

        public bool Checkpoint(CancellationToken ct)
            => _scheduler != null && _scheduler.Rotate(ref _slot, ct);
    }

    private bool Rotate(ref int slot, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        using var wake = ct.UnsafeRegister(static state =>
        {
            var s = (CpuScheduler)state!;
            lock (s._gate) Monitor.PulseAll(s._gate);
        }, this);
        lock (_gate)
        {
            if (slot < 0 || _threads[slot] != Environment.CurrentManagedThreadId)
                throw new InvalidOperationException("Invalid slice.");
            if (_depths[slot] != 1 || _closing || _waiting.Count == 0 ||
                _waiting.Count >= MaxQueuedOperations || _active < MaxConcurrency) return false;

            // Queue atomically with release. Never wait with a permit or lose
            // an admitted request to a full queue between Exit and Enter.
            var ticket = _spare.First;
            if (ticket == null) ticket = new LinkedListNode<byte>(0);
            else _spare.RemoveFirst();
            _waiting.AddLast(ticket);
            _threads[slot] = _depths[slot] = 0;
            slot = -1;
            _active--;
            _handoffs++;
            Monitor.PulseAll(_gate);
            try
            {
                // Closing rejects new work. Unlike new arrivals, an admitted
                // callback must finish. Dispose drains both tickets and owners.
                while (_active >= MaxConcurrency || _waiting.First != ticket)
                {
                    ct.ThrowIfCancellationRequested();
                    Monitor.Wait(_gate);
                }
                ct.ThrowIfCancellationRequested();
                slot = Claim();
                return true;
            }
            finally
            {
                _waiting.Remove(ticket);
                _spare.AddFirst(ticket);
                Monitor.PulseAll(_gate);
            }
        }
    }
}
