using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

static partial class Suite
{
    private static void CheckSynchronousShutdown(LoadedModel model, ModelLoader loader)
    {
        long baseline = loader.Budget.ReservedBytes;
        OnSingleThreadContext(() =>
        {
            using var session = model.CreateM2M100TranslationSession();
        }, "public synchronous Dispose");
        Check.Equal(baseline, loader.Budget.ReservedBytes, "synchronous disposal released private runtime");

        var scheduler = new SingleThreadScheduler();
        var scheduled = Task.Factory.StartNew(() =>
        {
            Check.Equal(null, SynchronizationContext.Current, "scheduler-only caller context");
            Check.Equal<TaskScheduler>(scheduler, TaskScheduler.Current, "custom scheduler owns caller");
            using var session = model.CreateM2M100TranslationSession();
        }, CancellationToken.None, TaskCreationOptions.None, scheduler);
        CheckNoCapture(scheduled, scheduler.Queued.Task, "public synchronous Dispose under a single-thread scheduler");
        Check.Equal(baseline, loader.Budget.ReservedBytes, "scheduler-bound shutdown released private runtime");

        OnSingleThreadContext(() =>
        {
            using var session = model.CreateM2M100TranslationSession();
            var pending = session.DisposeAsync();
            session.Dispose();
            pending.GetAwaiter().GetResult();
        }, "synchronous join of pending DisposeAsync");
        Check.Equal(baseline, loader.Budget.ReservedBytes, "joined shutdown released private runtime");

        using (var occupied = model.CreateM2M100TranslationSession())
        {
            long occupiedBytes = loader.Budget.ReservedBytes;
            OnSingleThreadContext(() =>
            {
                var error = Check.ThrowsEngine(EngineError.BudgetExceeded,
                    () => model.CreateM2M100TranslationSession(), "exhausted shared session slots");
                Check.Equal("sessions", error.ObjectName, "creation failed on shared session limit");
            }, "factory failure cleanup");
            Check.Equal(occupiedBytes, loader.Budget.ReservedBytes, "failed factory released its runtime reservation");
            Check.Equal(1, loader.Budget.ActiveSessions, "existing session survived another factory failure");
        }
        Check.Equal(0, loader.Budget.ActiveSessions, "all session slots released");
        Check.Equal(baseline, loader.Budget.ReservedBytes, "shutdown regression final budget");
        var trace = new ShutdownGuardTrace();
        using (var guarded = M2M100TranslationSession.Create(model, new() { MaxNewTokens = 1 }, trace))
        {
            trace.Session = guarded;
            guarded.Run(new("Hello, world!"));
            Check.Equal(true, trace.Rejected, "Core rejected shutdown from its own release callback");
        }
        Check.Equal(baseline, loader.Budget.ReservedBytes, "reentrant attempt preserved resource cleanup");
        Console.WriteLine("PASS dedicated-thread and thread-pool caller contexts, custom scheduler, sync/async join, factory failure cleanup and Core operation shutdown guard");
    }

    private static void OnSingleThreadContext(Action action, string label)
    {
        var context = new SingleThreadContext();
        var finished = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var caller = new Thread(() =>
        {
            SynchronizationContext.SetSynchronizationContext(context);
            try { action(); finished.SetResult(); }
            catch (Exception error) { finished.SetException(error); }
        }) { IsBackground = true };
        caller.Start();
        CheckNoCapture(finished.Task, context.Posted.Task, label + " on dedicated thread");

        var poolContext = new SingleThreadContext();
        var poolCaller = Task.Run(() =>
        {
            Check.Equal(true, Thread.CurrentThread.IsThreadPoolThread, "caller is a real pool worker");
            var previous = SynchronizationContext.Current;
            SynchronizationContext.SetSynchronizationContext(poolContext);
            try
            {
                action();
                Check.Equal<SynchronizationContext?>(poolContext, SynchronizationContext.Current, "restored pool caller context");
            }
            finally { SynchronizationContext.SetSynchronizationContext(previous); }
        });
        CheckNoCapture(poolCaller, poolContext.Posted.Task, label + " on pool worker");
    }

    private static void CheckNoCapture(Task finished, Task<Action> captured, string label)
    {
        // A blocked caller cannot pump its context or scheduler. Replay a captured continuation
        // only on regression, to let the runtime drain before reporting the failure.
        var timeout = TimeSpan.FromSeconds(15);
        var first = Task.WhenAny(finished, captured).WaitAsync(timeout).GetAwaiter().GetResult();
        if (first == captured)
        {
            captured.GetAwaiter().GetResult()();
            finished.WaitAsync(timeout).GetAwaiter().GetResult();
            throw new InvalidOperationException(label + " captured the blocked caller.");
        }
        finished.GetAwaiter().GetResult();
        Check.Equal(false, captured.IsCompleted, label + " captured the caller");
    }

    private sealed class SingleThreadContext : SynchronizationContext
    {
        internal readonly TaskCompletionSource<Action> Posted = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public override void Post(SendOrPostCallback callback, object? state) => Posted.SetResult(() => callback(state));
    }

    private sealed class SingleThreadScheduler : TaskScheduler
    {
        internal readonly TaskCompletionSource<Action> Queued = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private int _count;
        protected override void QueueTask(Task task)
        {
            if (Interlocked.Increment(ref _count) == 1)
                new Thread(() => TryExecuteTask(task)) { IsBackground = true }.Start();
            else Queued.SetResult(() => TryExecuteTask(task));
        }
        protected override IEnumerable<Task> GetScheduledTasks() => [];
        protected override bool TryExecuteTaskInline(Task task, bool taskWasPreviouslyQueued) => false;
    }

    private sealed class ShutdownGuardTrace : IM2M100Trace
    {
        internal M2M100TranslationSession Session = null!;
        internal bool Rejected;

        public void Checkpoint(M2M100Checkpoint checkpoint, int index)
        {
            if (checkpoint != M2M100Checkpoint.Disposed) return;
            // Outside the CPU permit, with Core's executing work still set in ExecutionContext.
            var previous = SynchronizationContext.Current;
            SynchronizationContext.SetSynchronizationContext(new SingleThreadContext());
            try
            {
                var error = Check.Throws<InvalidOperationException>(() =>
                {
                    var pending = Session.DisposeAsync();
                    if (pending.IsCompleted) pending.GetAwaiter().GetResult();
                }, "Core rejected own-operation shutdown");
                Check.Equal(true, error.Message.Contains("synchronous operation", StringComparison.Ordinal), "Core shutdown guard");
                Rejected = true;
            }
            finally { SynchronizationContext.SetSynchronizationContext(previous); }
        }
    }
}
