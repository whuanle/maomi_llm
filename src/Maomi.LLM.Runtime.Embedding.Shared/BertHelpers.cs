using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding;

// One producer (the request) dispatches a sequence of short operations.
// Reuse a pool callback for the next operation if it arrives soon enough.
// Each work item still acquires and releases a spare permit independently.
internal sealed class BertHelpers
{
    private readonly Worker[] _workers;
    private int _next;
    private CpuScheduler? _deferUntilSpare;

    private BertHelpers(int count)
    {
        _workers = new Worker[count];
        for (int i = 0; i < count; i++) _workers[i] = new Worker();
    }

    internal static bool TryCreateForInput(CpuScheduler scheduler, CpuKernelDispatch cpu,
        int threads, int tokens, bool packed, out Func<IThreadPoolWorkItem, bool>? queue)
    {
        queue = null;
        if (threads < 2 || tokens < 8) return false;
        // A long forward can outlive the other requests in a shared budget.
        // Keep its dispatcher even at saturation. Each operator still checks
        // AvailableWorkers and a callback must acquire a spare CPU permit.
        if (packed && cpu.UsesFp32Fma && threads <= 4 && tokens >= 128)
        {
            var helpers = new BertHelpers(threads - 1) { _deferUntilSpare = scheduler };
            queue = helpers.Queue;
            return true;
        }
        if (scheduler.ActiveCompute >= scheduler.MaxConcurrency) return false;
        queue = Create(scheduler, cpu, threads);
        return true;
    }

    internal static Func<IThreadPoolWorkItem, bool>? Create(CpuScheduler scheduler,
        CpuKernelDispatch cpu, int threads)
    {
        if (!cpu.UsesFp32Fma || threads is < 2 or > 4) return null;
        // When most permits are already busy, let the owner finish its
        // request instead of chasing short gaps between other requests.
        if (scheduler.ActiveCompute > scheduler.MaxConcurrency / 2)
            return static _ => false;
        return new BertHelpers(threads - 1).Queue;
    }

    private bool Queue(IThreadPoolWorkItem item)
    {
        // Wait past isolated gaps between two requests before the first post.
        if (_deferUntilSpare is { } scheduler)
        {
            if (scheduler.ActiveCompute > scheduler.MaxConcurrency / 2) return false;
            _deferUntilSpare = null;
        }
        for (int i = 0; i < _workers.Length; i++)
        {
            var worker = _workers[_next];
            if (++_next == _workers.Length) _next = 0;
            if (worker.TryPost(item)) return true;
        }
        // A delayed worker may still have a pending callback. The owner
        // always drains any remaining work, even under pool starvation.
        return false;
    }

    private sealed class Worker : IThreadPoolWorkItem
    {
        // self: stopped, null: running, other: exactly one item pending.
        private IThreadPoolWorkItem? _next;

        internal Worker() => _next = this;

        internal bool TryPost(IThreadPoolWorkItem item)
        {
            if (Interlocked.CompareExchange(ref _next, item, null) is null) return true;
            if (Interlocked.CompareExchange(ref _next, item, this) != this) return false;
            bool queued = false;
            try
            {
                queued = ThreadPool.UnsafeQueueUserWorkItem(this, preferLocal: false);
                return queued;
            }
            finally
            {
                if (!queued) Volatile.Write(ref _next, this);
            }
        }

        void IThreadPoolWorkItem.Execute()
        {
            do
            {
                Interlocked.Exchange(ref _next, null)!.Execute();
                // No CPU permit or borrowed buffer is held between jobs.
                for (int i = 0; i < 128 && Volatile.Read(ref _next) is null; i++)
                    Thread.SpinWait(24);
            } while (Interlocked.CompareExchange(ref _next, this, null) is not null);
        }
    }
}
