using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.State;
using Maomi.LLM.Runtime.Tests;

internal static class InferenceRuntimeTests
{
    internal static IReadOnlyList<TestCase> All =>
    [
        new("identities-budget-adapter-and-lightweight-session", Identities),
        new("caller-worker-yield-cancel-reuse-and-close", CallerWorker),
        new("dedicated-workers-overlap-reuse-and-join", DedicatedWorkers),
        new("single-writer-queued-and-running", Busy),
        new("independent-session-overlap-and-cache-isolation", Overlap),
        new("revision-stale-reset-and-sequence", Revisions),
        new("bounded-admission-and-negative-declarations", Admission),
        new("retained-input-and-budget-rollback", RetainedBudget),
        new("yielded-work-requeues-at-fifo-tail", Fairness),
        new("queued-cancel-unlinks-without-worker", QueuedCancel),
        new("running-cancel-waits-and-rolls-back", RunningCancel),
        new("timeout-waits-for-running-step", RunningTimeout),
        new("constructor-step-disposal-failures-and-worker-recovery", Failures),
        new("stream-full-terminal-and-kv-rollback", StreamFull),
        new("stream-delta-limit-and-stream-disabled", DeltaLimit),
        new("stream-total-event-and-character-limits", StreamTotals),
        new("cancellation-versus-commit-decision", CancelCommit),
        new("owner-close-retains-model-until-task-joins", OwnerClose),
        new("session-and-runtime-close-join-all-workers", Shutdown),
        new("disposal-reentrancy-and-throwing-cancellation-callback", Reentrancy),
        new("idle-cache-needs-context-and-explicit-rebuild", IdleCache),
        new("idle-session-and-terminal-record-expiration", Expiration),
        new("terminal-record-count-and-no-idempotency", TerminalBound),
        new("workspace-cleared-and-context-facade-surface", ScopeSurface),
        new("workspace-reuse-preserves-yields-and-clears-terminal-boundaries", WorkspaceReuse),
        new("scratch-budget-failure-rolls-back-and-recovers", ScratchBudget),
        new("cancelled-queue-wakes-remain-bounded", WakeBound),
        new("failed-rebuild-preserves-needs-context", FailedRebuild),
        new("cpu-admission-precedes-operation-construction", CpuAdmission),
        new("queued-timeout-is-immediate-and-context-is-idle-only", QueuedTimeout),
        new("hostile-exception-diagnostics-cannot-kill-worker", HostileException),
        new("inherited-execution-context-expires-after-task", DescendantContext),
        new("completion-joins-running-cancellation-callback", CancellationCallbackJoin),
        new("cancel-during-disposal-skips-sealed-token-callbacks", CancelDuringDisposal),
        new("runtime-shutdown-joins-session-physical-release", PhysicalReleaseJoin),
        new("resource-release-callback-reentrancy-and-ancestor-guard", ReleaseReentrancy),
        new("timeout-deadline-sampled-once-for-timer-due-time", TimerDueRace),
        new("model-runtime-factory-shares-budget-and-reuses-worker-scratch", ModelRuntimeFactory),
        new("per-input-declarations-admit-before-create-and-recover", InputDeclarations),
        new("bounded-error-metadata-and-compatibility-categories", ErrorMetadata),
        new("transferred-input-releases-on-success-cancel-and-create-failure", InputRelease),
        new("throwing-input-release-cannot-strand-runtime", InputReleaseFailure),
    ];
    private delegate InferenceStep<int> Step(InferenceContext context, CancellationToken token);
    private sealed class Operation(Step step, Action? dispose = null) : InferenceOperation<int>
    {
        public override InferenceStep<int> ExecuteStep(InferenceContext context, CancellationToken cancellationToken) => step(context, cancellationToken);
        public override void Dispose() => dispose?.Invoke();
    }
    private sealed class Program(Func<int, InferenceOperation<int>> factory) : InferenceProgram<int, int>
    {
        internal int Scratch = 32, Creates, Releases;
        internal long State = 256, Input = 4;
        internal bool Reuse;
        internal Action<int>? OnRelease;
        public override int WorkspaceBytes => Scratch;
        public override long OperationStateBytes => State;
        public override bool ReuseWorkspaceAcrossYields => Reuse;
        public override long GetInputBytes(int input) => Input;
        public override void ReleaseInput(int input) { Interlocked.Increment(ref Releases); OnRelease?.Invoke(input); }
        public override InferenceOperation<int> CreateOperation(int input) { Interlocked.Increment(ref Creates); return factory(input); }
    }
    private sealed class DeclaredProgram : InferenceProgram<int,int>
    {
        internal int Creates;
        public override int WorkspaceBytes => 1024;
        public override long OperationStateBytes => 1024;
        public override long GetInputBytes(int input) => input == 9 ? long.MaxValue : 4;
        public override int GetWorkspaceBytes(int input) => input switch { -1 => -1, 2 => 1025, 3 => throw new OverflowException("declaration"), 6 => 1, _ => 0 };
        public override long GetOperationStateBytes(int input) => input switch { 4 => -1, 5 => 1025, 7 => 1, 8 => throw new InvalidOperationException("state declaration"), _ => 0 };
        public override InferenceOperation<int> CreateOperation(int input)
        { Creates++; return new Operation((_,_) => InferenceStep<int>.Complete(input)); }
    }
    private static void InputDeclarations(TestContext test)
    {
        using Host h = new(test, One with { MaxWorkspaceBytes = 0, MaxOperationStateBytes = 0 });
        DeclaredProgram p = new(); var s = h.Runtime.CreateSession(h.Model,h.Adapter,p);
        AssertEx.Throws<ArgumentOutOfRangeException>(() => s.Submit(-1));
        AssertEx.Throws<EngineException>(() => s.Submit(2));
        AssertEx.Throws<OverflowException>(() => s.Submit(3));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => s.Submit(4));
        AssertEx.Throws<EngineException>(() => s.Submit(5));
        AssertEx.Throws<EngineException>(() => s.Submit(6));
        AssertEx.Throws<EngineException>(() => s.Submit(7));
        AssertEx.Throws<InvalidOperationException>(() => s.Submit(8));
        AssertEx.Equal(EngineError.BudgetExceeded, AssertEx.Throws<EngineException>(() => s.Submit(9)).Code);
        AssertEx.Equal(0,p.Creates); AssertEx.True(!s.Snapshot.Busy);
        using (var pressure = h.Budget.Reserve(h.Budget.CapacityBytes-h.Budget.ReservedBytes-1024))
            AssertEx.Throws<EngineException>(() => s.Submit(0));
        Done(s.Submit(0)); AssertEx.Equal(1,p.Creates);
    }
    private static void InputRelease(TestContext test)
    {
        using Host h = new(test, One); using ManualResetEventSlim entered = new(), release = new();
        Program successful = Success; var session = h.Runtime.CreateSession(h.Model, h.Adapter, successful);
        Done(session.Submit(1)); AssertEx.Equal(0, successful.Releases);
        Program blocking = new(_ => new Operation((_, _) => { entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); }));
        var blocker = h.Runtime.CreateSession(h.Model, h.Adapter, blocking);
        var running = blocker.Submit(1); Wait(entered);
        var queued = session.Submit(2); AssertEx.True(queued.Cancel()); Done(queued, InferenceTaskStatus.Cancelled);
        AssertEx.Equal(1, successful.Releases);
        release.Set(); Done(running);
        Program failing = new(_ => throw new InvalidOperationException("create-failure"));
        var failureSession = h.Runtime.CreateSession(h.Model, h.Adapter, failing);
        AssertEx.Equal("create-failure", Done(failureSession.Submit(3), InferenceTaskStatus.Failed).Error!.Message);
        AssertEx.Equal(1, failing.Releases);
    }
    private static void InputReleaseFailure(TestContext test)
    {
        {
            using Host h = new(test, One); using ManualResetEventSlim entered = new(), release = new();
            int underGate = 0;
            Program blocking = new(_ => new Operation((_, _) => { entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); }));
            var blocker = h.Runtime.CreateSession(h.Model, h.Adapter, blocking);
            Program queuedProgram = new(_ => new Operation((_, _) => InferenceStep<int>.Complete(2)))
            {
                OnRelease = _ => { if (Monitor.IsEntered(h.Runtime.Gate)) Interlocked.Increment(ref underGate); throw new Exception("release-secondary"); }
            };
            var queuedSession = h.Runtime.CreateSession(h.Model, h.Adapter, queuedProgram);
            long reserved = h.Budget.ReservedBytes;
            try
            {
                var running = blocker.Submit(1); Wait(entered); var queued = queuedSession.Submit(2);
                AssertEx.True(queued.Cancel()); Done(queued, InferenceTaskStatus.Cancelled);
                AssertEx.Equal(1, queuedProgram.Releases); AssertEx.Equal(0, underGate); AssertEx.Equal(4L, h.Runtime.RetainedInputBytes);
                AssertEx.True(!queuedSession.Snapshot.Busy); release.Set(); Done(running);
                AssertEx.Equal(0L, h.Runtime.RetainedInputBytes);
                AssertEx.Equal(reserved + blocking.Scratch + 128L, h.Budget.ReservedBytes);
                Done(queuedSession.Submit(3));
            }
            finally { release.Set(); }
        }
        {
            using Host h = new(test, One); int underGate = 0;
            Program p = new(input => input == 1
                ? throw new InvalidOperationException("create-original")
                : new Operation((_, _) => InferenceStep<int>.Complete(input)))
            {
                OnRelease = _ => { if (Monitor.IsEntered(h.Runtime.Gate)) Interlocked.Increment(ref underGate); throw new Exception("release-secondary"); }
            };
            var session = h.Runtime.CreateSession(h.Model, h.Adapter, p); long reserved = h.Budget.ReservedBytes;
            var createResult = Join(session.Submit(1).Completion);
            AssertEx.Equal(InferenceTaskStatus.Failed, createResult.Status, "create failure status");
            AssertEx.Equal("create-original", createResult.Error!.Message);
            AssertEx.Equal(1, p.Releases); AssertEx.Equal(0, underGate); AssertEx.Equal(0L, h.Runtime.RetainedInputBytes);
            AssertEx.Equal(reserved + p.Scratch + 128L, h.Budget.ReservedBytes);
            AssertEx.Equal(2, Done(session.Submit(2)).Output);
        }
        {
            ThrowingTimerClock clock = new(); using Host h = new(test, One, clock);
            Program p = new(input => new Operation((_, _) => InferenceStep<int>.Complete(input)))
            { OnRelease = _ => throw new Exception("release-secondary") };
            var session = h.Runtime.CreateSession(h.Model, h.Adapter, p); long reserved = h.Budget.ReservedBytes;
            var task = session.Submit(1, new() { Timeout = TimeSpan.FromSeconds(1) }); AssertEx.Equal(1, clock.Calls);
            var result = Join(task.Completion);
            AssertEx.Equal(InferenceTaskStatus.Failed, result.Status, "attachment failure status");
            AssertEx.Equal("timer-attachment", result.Error!.Message); AssertEx.Equal(1, p.Releases);
            AssertEx.Equal(0L, h.Runtime.RetainedInputBytes); AssertEx.Equal(reserved, h.Budget.ReservedBytes);
            AssertEx.Equal(2, Done(session.Submit(2)).Output);
        }
        {
            using Host h = new(test, One); using ManualResetEventSlim entered = new(), release = new();
            Program blocking = new(_ => new Operation((_, _) => { entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); }));
            var blocker = h.Runtime.CreateSession(h.Model, h.Adapter, blocking);
            Program queuedProgram = new(_ => new Operation((_, _) => InferenceStep<int>.Complete(2)))
            { OnRelease = _ => throw new Exception("release-secondary") };
            var queuedSession = h.Runtime.CreateSession(h.Model, h.Adapter, queuedProgram);
            try
            {
                var running = blocker.Submit(1); Wait(entered); var queued = queuedSession.Submit(2);
                Task shutdown = h.Runtime.DisposeAsync().AsTask(); Done(queued, InferenceTaskStatus.Cancelled);
                AssertEx.Equal(1, queuedProgram.Releases); AssertEx.True(!shutdown.IsCompleted);
                release.Set(); Done(running, InferenceTaskStatus.Cancelled); Join(shutdown);
                AssertEx.Equal(0L, h.Runtime.RetainedInputBytes); AssertEx.Equal(0, h.Runtime.SessionCount);
                AssertEx.Equal(h.ModelBytes, h.Budget.ReservedBytes);
            }
            finally { release.Set(); }
        }
    }
    private static void ErrorMetadata(TestContext test)
    {
        using Host h = new(test,One);
        var s = h.Runtime.CreateSession(h.Model,h.Adapter,new Program(input => new Operation((_,_) => throw (input switch
        {
            0 => new ArgumentNullException(new string('p',300)),
            1 => new ArgumentOutOfRangeException("range"),
            2 => new ObjectDisposedException(new string('o',300)),
            _ => new EngineException(EngineError.UnsupportedProfile,new string('m',2000),new string('n',300))
        }))));
        var a = Done(s.Submit(0),InferenceTaskStatus.Failed).Error!;
        AssertEx.Equal(128,a.ParameterName!.Length); AssertEx.True(InferenceCompatibility.CreateException(a) is ArgumentNullException);
        var b = Done(s.Submit(1),InferenceTaskStatus.Failed).Error!;
        AssertEx.True(InferenceCompatibility.CreateException(b) is ArgumentOutOfRangeException { ParamName: "range" });
        var c = Done(s.Submit(2),InferenceTaskStatus.Failed).Error!;
        AssertEx.Equal(128,c.ObjectName!.Length); AssertEx.True(InferenceCompatibility.CreateException(c) is ObjectDisposedException);
        var d = Done(s.Submit(3),InferenceTaskStatus.Failed).Error!;
        AssertEx.Equal(512,d.Message.Length); AssertEx.Equal(128,d.ObjectName!.Length);
        AssertEx.True(InferenceCompatibility.CreateException(d) is EngineException { Code: EngineError.UnsupportedProfile });
    }
    private sealed class Host : IDisposable
    {
        internal readonly MemoryBudget Budget;
        internal readonly Adapter Adapter = new();
        internal readonly LoadedModel Model;
        internal readonly InferenceRuntime Runtime;
        internal readonly long ModelBytes;
        internal Host(TestContext context, InferenceRuntimeOptions? options = null, TimeProvider? clock = null, int cpus = 2)
        {
            Budget = new(64 * 1024 * 1024, 16, cpus);
            Model = new ModelLoader(new() { MaxSessions = 16, MaxCpuConcurrency = cpus }, Budget, new(Adapter)).Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
            ModelBytes = Budget.ReservedBytes;
            Runtime = new(Budget, options ?? new() { WorkerCount = 2, MaxSessions = 8, MaxQueuedTasks = 8 }, clock);
        }
        public void Dispose()
        {
            Join(Runtime.DisposeAsync().AsTask()); Model.Dispose();
            AssertEx.Equal(0L, Budget.ReservedBytes); AssertEx.Equal(0, Budget.ActiveSessions);
            AssertEx.Equal(0, Budget.CpuScheduler.ActiveCompute); AssertEx.Equal(0, Budget.CpuScheduler.QueuedOperations);
            AssertEx.Equal(0, Budget.CpuScheduler.ParallelOperations);
            bool ran = false; Budget.CpuScheduler.Execute(_ => ran = true); AssertEx.True(ran); Budget.CpuScheduler.Dispose();
        }
    }
    private static readonly TimeSpan Watchdog = TimeSpan.FromSeconds(15);
    private static void Join(Task task) => task.WaitAsync(Watchdog).GetAwaiter().GetResult();
    private static T Join<T>(Task<T> task) => task.WaitAsync(Watchdog).GetAwaiter().GetResult();
    private static void Wait(ManualResetEventSlim barrier) { if (!barrier.Wait(Watchdog)) throw new Exception("Barrier watchdog expired."); }
    private static InferenceRuntimeOptions One => new() { WorkerCount = 1, MaxQueuedTasks = 4, MaxSessions = 8 };
    private static KvCacheLayout Layout => new(1, 1, 1, 64, KvCacheElementType.Float32, 2);
    private static InferenceSessionOptions Cached => new() { KvCacheLayout = Layout };
    private static Program Success => new(input => new Operation((_, _) => InferenceStep<int>.Complete(input)));
    private static void Code(Action action, EngineError code)
    {
        try { action(); } catch (EngineException error) when (error.Code == code) { return; }
        throw new Exception($"Expected {code}.");
    }
    private static void Fill(InferenceContext context, int id)
    {
        var cache = context.Cache; int offset = cache.ValidTokenCount;
        Span<byte> value = stackalloc byte[4]; value.Fill((byte)id);
        cache.EnsureCapacity(offset + 1); cache.WriteKeys(0, offset, value); cache.WriteValues(0, offset, value);
        cache.WriteTokenIds(offset, [id]); cache.AdvanceTo(offset + 1);
    }
    private static InferenceResult<int> Done(InferenceTask<int> task, InferenceTaskStatus status = InferenceTaskStatus.Completed)
    {
        var result = Join(task.Completion); AssertEx.Equal(status, result.Status); AssertEx.Equal(status, task.Snapshot.Status); return result;
    }
    private static List<InferenceEvent> Events(InferenceTask<int> task) => Join(Collect(task.Events));
    private static async Task<List<InferenceEvent>> Collect(IAsyncEnumerable<InferenceEvent> events)
    {
        List<InferenceEvent> result = []; await foreach (var item in events) result.Add(item); return result;
    }

    private static void CallerWorker(TestContext test)
    {
        var options = new InferenceRuntimeOptions { RunOnCallingThread = true, MaxSessions = 1, MaxQueuedTasks = 0 };
        using Host host = new(test, options);
        AssertEx.Throws<ArgumentException>(() => new InferenceRuntime(host.Budget, options with { WorkerCount = 2 }));
        AssertEx.Throws<ArgumentException>(() => new InferenceRuntime(host.Budget, options with { MaxQueuedTasks = 1 }));
        AssertEx.Throws<ArgumentException>(() => new InferenceRuntime(host.Budget, options with { UseDedicatedWorkers = true }));
        using var entered = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        using var stop = new CancellationTokenSource();
        var program = new Program(input =>
        {
            int step = 0;
            return new Operation((_, token) =>
            {
                AssertEx.True(host.Budget.CpuScheduler.IsExecutingOnCurrentThread);
                if (input == 1) stop.Cancel();
                if (input == 2)
                {
                    entered.Set();
                    AssertEx.True(token.WaitHandle.WaitOne(Watchdog));
                    Wait(release);
                }
                token.ThrowIfCancellationRequested();
                return ++step == 1 ? InferenceStep<int>.Yield() : InferenceStep<int>.Complete(Environment.CurrentManagedThreadId);
            });
        });
        var session = host.Runtime.CreateSession(host.Model, host.Adapter, program);
        AssertEx.Throws<ArgumentException>(() => session.Submit(0, new() { Streaming = true }));
        host.Budget.CpuScheduler.Execute(_ => AssertEx.Throws<InvalidOperationException>(() => session.Submit(0)));
        Done(session.Submit(1, cancellationToken: stop.Token), InferenceTaskStatus.Cancelled);
        // Only the already-cancelled submission returns its unclaimed input.
        Done(session.Submit(0, cancellationToken: stop.Token), InferenceTaskStatus.Cancelled);
        var result = session.Submit(0);
        AssertEx.True(result.Completion.IsCompleted);
        AssertEx.Equal(Environment.CurrentManagedThreadId, Done(result).Output);
        AssertEx.Equal(1L, session.Snapshot.Revision);
        var running = Task.Run(() => session.Submit(2));
        Wait(entered);
        Task closed;
        try
        {
            Code(() => session.Submit(0), EngineError.SessionBusy);
            closed = host.Runtime.DisposeAsync().AsTask();
            AssertEx.True(SpinWait.SpinUntil(() => session.Snapshot.Closing, Watchdog));
            AssertEx.True(!closed.IsCompleted);
        }
        finally { release.Set(); }
        Done(Join(running), InferenceTaskStatus.Cancelled);
        Join(closed);
        AssertEx.Equal(3, program.Creates);
        AssertEx.Equal(1, program.Releases);
    }

    private static void DedicatedWorkers(TestContext test)
    {
        using Host host = new(test, One with { WorkerCount = 2, UseDedicatedWorkers = true });
        using var barrier = new Barrier(2);
        var program = new Program(_ => new Operation((_, token) =>
        {
            AssertEx.True(!Thread.CurrentThread.IsThreadPoolThread);
            AssertEx.True(barrier.SignalAndWait(Watchdog, token));
            return InferenceStep<int>.Complete(Environment.CurrentManagedThreadId);
        }));
        var a = host.Runtime.CreateSession(host.Model, host.Adapter, program);
        var b = host.Runtime.CreateSession(host.Model, host.Adapter, program);
        HashSet<int> threads = [];
        for (int i = 0; i < 4; i++)
        {
            var left = a.Submit(i);
            var right = b.Submit(i);
            threads.Add(Done(left).Output);
            threads.Add(Done(right).Output);
            AssertEx.Equal(2, threads.Count);
        }
        AssertEx.Equal(2, host.Budget.CpuScheduler.HighWaterCompute);
    }

    private static void ModelRuntimeFactory(TestContext test)
    {
        using Host h = new(test, One);
        AssertEx.True(!h.Budget.CpuScheduler.IsExecutingOnCurrentThread);
        h.Budget.CpuScheduler.Execute(_ => AssertEx.True(h.Budget.CpuScheduler.IsExecutingOnCurrentThread));
        AssertEx.True(!h.Budget.CpuScheduler.IsExecutingOnCurrentThread);
        long before = h.Budget.ReservedBytes;
        var runtime = h.Model.CreateInferenceRuntime(One);
        try
        {
            Program program = new(_ => new Operation((context, _) =>
            {
                context.WithWorkspace(0, 4 * 1024 * 1024, static (bytes, _) =>
                {
                    AssertEx.True(bytes.IndexOfAnyExcept((byte)0) < 0);
                    bytes.Fill(42);
                }, 0);
                return InferenceStep<int>.Complete(1);
            })) { Scratch = 4 * 1024 * 1024 };
            var session = runtime.CreateSession(h.Model, h.Adapter, program);
            AssertEx.Equal(1, h.Budget.ActiveSessions);
            Done(session.Submit(1));
            Done(session.Submit(1));
            long warm = h.Budget.ReservedBytes, allocated = GC.GetTotalAllocatedBytes(true);
            Done(session.Submit(1));
            AssertEx.True(GC.GetTotalAllocatedBytes(true) - allocated < program.Scratch, "Warm task reallocated the worker arena.");
            AssertEx.Equal(warm, h.Budget.ReservedBytes);
            using (var pressure = h.Budget.Reserve(h.Budget.CapacityBytes-h.Budget.ReservedBytes-64*1024))
                Done(session.Submit(1)); // Existing admitted arena must not be charged a second time.
            runtime.TrimIdleResources();
            AssertEx.Equal(warm - program.Scratch - 128, h.Budget.ReservedBytes);
            Done(session.Submit(1)); // explicit trim releases storage, next execution re-admits it
            AssertEx.Equal(warm, h.Budget.ReservedBytes);
            Join(session.DisposeAsync().AsTask());
        }
        finally { Join(runtime.DisposeAsync().AsTask()); }
        AssertEx.Equal(before, h.Budget.ReservedBytes); AssertEx.Equal(0, h.Budget.ActiveSessions);
    }

    private static void Identities(TestContext test)
    {
        using Host h = new(test); long before = h.Budget.ReservedBytes;
        AssertEx.Throws<ArgumentException>(() => new InferenceRuntime(new(1, 1), new() { WorkerCount = 0 }));
        Code(() => h.Runtime.CreateSession(h.Model, new Adapter(), Success), EngineError.UnsupportedProfile);
        AssertEx.Equal(before, h.Budget.ReservedBytes); AssertEx.Equal(0, h.Budget.ActiveSessions);
        var a = h.Runtime.CreateSession(h.Model, h.Adapter, Success);
        var b = h.Runtime.CreateSession(h.Model, h.Adapter, Success);
        AssertEx.True(h.Model.InstanceId.Value != Guid.Empty && a.SessionId != b.SessionId && a.SequenceId != b.SequenceId);
        AssertEx.Equal(h.Model.InstanceId, a.ModelInstanceId);
        AssertEx.True(h.Budget.ReservedBytes - before < 4096); // two logical sessions do not each reserve legacy workspace
        var task = a.Submit(9); AssertEx.Equal(9, Done(task).Output);
        AssertEx.True(task.TaskId.Value != Guid.Empty && task.Snapshot.TaskId == task.TaskId);
        AssertEx.True(task.Snapshot.SessionId == a.SessionId && task.Snapshot.SequenceId == a.SequenceId && task.Snapshot.ModelInstanceId == h.Model.InstanceId);
        AssertEx.True(!h.Runtime.TryGetTask(new(Guid.NewGuid()), out _) && !h.Runtime.Cancel(new(Guid.NewGuid())));
        Join(a.DisposeAsync().AsTask()); Join(b.DisposeAsync().AsTask());
        MemoryBudget otherBudget = new(1_000_000, 16);
        InferenceRuntime otherRuntime = new(otherBudget, One);
        AssertEx.Throws<ArgumentException>(() => otherRuntime.CreateSession(h.Model, h.Adapter, Success));
        AssertEx.Equal(0, otherBudget.ActiveSessions); Join(otherRuntime.DisposeAsync().AsTask()); AssertEx.Equal(0L, otherBudget.ReservedBytes);
    }
    private static void Busy(TestContext test)
    {
        using Host h = new(test, One); using ManualResetEventSlim entered = new(), release = new();
        Program block = new(_ => new Operation((_, _) => { entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); }));
        var a = h.Runtime.CreateSession(h.Model, h.Adapter, block); var b = h.Runtime.CreateSession(h.Model, h.Adapter, Success);
        try
        {
            var first = a.Submit(1); Wait(entered); var second = b.Submit(2);
            Code(() => a.Submit(3), EngineError.SessionBusy); Code(() => b.Submit(4), EngineError.SessionBusy);
            AssertEx.Equal(1, block.Creates); release.Set(); Done(first); Done(second);
        }
        finally { release.Set(); }
    }
    private static void Overlap(TestContext test)
    {
        using Host h = new(test); using ManualResetEventSlim aEntered = new(), bEntered = new(), release = new();
        Program program = new(input => new Operation((context, _) =>
        {
            if (input < 0) { Span<int> ids = stackalloc int[1]; context.Cache.ReadTokenIds(0, ids); return InferenceStep<int>.Complete(ids[0]); }
            Fill(context, input); (input == 11 ? aEntered : bEntered).Set(); Wait(release); return InferenceStep<int>.Complete(input);
        }));
        var a = h.Runtime.CreateSession(h.Model, h.Adapter, program, Cached); var b = h.Runtime.CreateSession(h.Model, h.Adapter, program, Cached);
        try
        {
            var x = a.Submit(11); var y = b.Submit(22); Wait(aEntered); Wait(bEntered);
            AssertEx.Equal(2, h.Budget.CpuScheduler.ActiveCompute); AssertEx.Equal(0, a.Snapshot.CachedTokenCount); release.Set(); Done(x); Done(y);
            AssertEx.Equal(1, a.Snapshot.CachedTokenCount); AssertEx.Equal(1L, b.Snapshot.Revision);
            AssertEx.Equal(11, Done(a.Submit(-1)).Output); AssertEx.Equal(22, Done(b.Submit(-1)).Output);
        }
        finally { release.Set(); }
        // Sessions retain their exact program; verify cache isolation through a second input interpreted by the same operation.
        Join(a.DisposeAsync().AsTask()); Join(b.DisposeAsync().AsTask()); AssertEx.Equal(0, h.Budget.ActiveSessions);
        var c = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(input => new Operation((context, _) =>
        { if (input > 0) Fill(context, input); Span<int> ids = stackalloc int[1]; context.Cache.ReadTokenIds(0, ids); return InferenceStep<int>.Complete(ids[0]); })), Cached);
        AssertEx.Equal(31, Done(c.Submit(31)).Output); AssertEx.Equal(31, Done(c.Submit(0)).Output);
    }
    private static void Revisions(TestContext test)
    {
        using Host h = new(test); Program p = new(input => new Operation((context, _) => { Fill(context, input); return InferenceStep<int>.Complete(input); }));
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, p, Cached); var sequence = s.SequenceId;
        Done(s.Submit(1, new() { ExpectedRevision = 0 })); int creates = p.Creates;
        Code(() => s.Submit(2, new() { ExpectedRevision = 0 }), EngineError.StaleSessionRevision); AssertEx.Equal(creates, p.Creates);
        s.ResetSession(); AssertEx.Equal(2L, s.Snapshot.Revision); AssertEx.Equal(0, s.Snapshot.CachedTokenCount); AssertEx.True(sequence != s.SequenceId);
        Done(s.Submit(3, new() { ExpectedRevision = 2 })); AssertEx.Equal(3L, s.Snapshot.Revision);
    }
    private static void Admission(TestContext test)
    {
        using Host h = new(test, One with { MaxQueuedTasks = 1, MaxSessions = 3 }); using ManualResetEventSlim entered = new(), release = new();
        Program p = new(_ => new Operation((_, _) => { entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); }));
        var a = h.Runtime.CreateSession(h.Model, h.Adapter, p); var b = h.Runtime.CreateSession(h.Model, h.Adapter, Success);
        var c = h.Runtime.CreateSession(h.Model, h.Adapter, Success);
        Code(() => h.Runtime.CreateSession(h.Model, h.Adapter, Success), EngineError.BudgetExceeded);
        try
        {
            var running = a.Submit(1); Wait(entered); var queued = b.Submit(2); long bytes = h.Budget.ReservedBytes;
            Code(() => b.Submit(3), EngineError.SessionBusy); AssertEx.Equal(bytes, h.Budget.ReservedBytes);
            Code(() => c.Submit(3), EngineError.BudgetExceeded); AssertEx.Equal(bytes, h.Budget.ReservedBytes); AssertEx.True(!c.Snapshot.Busy);
            release.Set(); Done(running); Done(queued);
        }
        finally { release.Set(); }
        p.Scratch = -1; long baseline = h.Budget.ReservedBytes;
        AssertEx.Throws<ArgumentOutOfRangeException>(() => a.Submit(1)); p.Scratch = 0; p.State = -1;
        AssertEx.Throws<ArgumentOutOfRangeException>(() => a.Submit(1)); p.State = 0; p.Input = -1;
        AssertEx.Throws<ArgumentOutOfRangeException>(() => a.Submit(1)); AssertEx.Equal(baseline, h.Budget.ReservedBytes);
        AssertEx.True(!a.Snapshot.Busy); AssertEx.Equal(0, h.Runtime.ActiveTaskCount);
    }
    private static void RetainedBudget(TestContext test)
    {
        using Host h = new(test, One with { MaxRetainedInputBytes = 8, MaxQueuedTasks = 0 }); using ManualResetEventSlim entered = new(), release = new();
        Program p = new(_ => new Operation((_, _) => { entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); })) { Input = 8 };
        var a = h.Runtime.CreateSession(h.Model, h.Adapter, p); var b = h.Runtime.CreateSession(h.Model, h.Adapter, Success);
        try
        {
            var task = a.Submit(1); Wait(entered); long bytes = h.Budget.ReservedBytes;
            Code(() => b.Submit(1), EngineError.BudgetExceeded); AssertEx.Equal(bytes, h.Budget.ReservedBytes); AssertEx.True(!b.Snapshot.Busy);
            AssertEx.Equal(8L, h.Runtime.RetainedInputBytes); release.Set(); Done(task); AssertEx.Equal(0L, h.Runtime.RetainedInputBytes);
        }
        finally { release.Set(); }
        p.Input = 9; Code(() => a.Submit(1), EngineError.BudgetExceeded); AssertEx.True(!a.Snapshot.Busy);
        p.Input = 4; using MemoryReservation pressure = h.Budget.Reserve(h.Budget.CapacityBytes - h.Budget.ReservedBytes);
        Code(() => a.Submit(1), EngineError.BudgetExceeded); AssertEx.True(!a.Snapshot.Busy); AssertEx.Equal(0L, h.Runtime.RetainedInputBytes);
    }
    private static void Fairness(TestContext test)
    {
        using Host h = new(test, One); using ManualResetEventSlim entered = new(), release = new(); List<int> order = [];
        Program aProgram = new(_ => { int step = 0; return new Operation((_, _) => { order.Add(++step); if (step == 1) { entered.Set(); Wait(release); return InferenceStep<int>.Yield(); } return InferenceStep<int>.Complete(1); }); });
        Program bProgram = new(_ => new Operation((_, _) => { order.Add(99); return InferenceStep<int>.Complete(2); }));
        var a = h.Runtime.CreateSession(h.Model, h.Adapter, aProgram); var b = h.Runtime.CreateSession(h.Model, h.Adapter, bProgram);
        try { var x = a.Submit(1); Wait(entered); var y = b.Submit(2); release.Set(); Done(x); Done(y); AssertEx.True(order.SequenceEqual([1, 99, 2])); }
        finally { release.Set(); }
    }
    private static void QueuedCancel(TestContext test)
    {
        using Host h = new(test, One); using ManualResetEventSlim entered = new(), release = new();
        var a = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((_, _) => { entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); })));
        Program p = Success; var b = h.Runtime.CreateSession(h.Model, h.Adapter, p);
        try
        {
            var running = a.Submit(1); Wait(entered); var queued = b.Submit(2); AssertEx.True(h.Runtime.Cancel(queued.TaskId));
            Done(queued, InferenceTaskStatus.Cancelled); AssertEx.Equal(0, p.Creates); AssertEx.True(!b.Snapshot.Busy && !running.Completion.IsCompleted);
            release.Set(); Done(running);
        }
        finally { release.Set(); }
    }
    private static void RunningCancel(TestContext test)
    {
        using Host h = new(test, One); using ManualResetEventSlim entered = new(), release = new();
        Program p = new(input => new Operation((context, _) => { Fill(context, input); if (input == 2) { entered.Set(); Wait(release); } return InferenceStep<int>.Complete(input); }));
        var session = h.Runtime.CreateSession(h.Model, h.Adapter, p, Cached); Done(session.Submit(1));
        try
        {
            var task = session.Submit(2); Wait(entered); AssertEx.True(task.Cancel()); AssertEx.True(task.Snapshot.CancellationRequested && !task.Completion.IsCompleted);
            AssertEx.True(session.Snapshot.Busy); AssertEx.Equal(1, session.Snapshot.CachedTokenCount); release.Set(); Done(task, InferenceTaskStatus.Cancelled);
            AssertEx.Equal(1, session.Snapshot.CachedTokenCount); AssertEx.Equal(1L, session.Snapshot.Revision);
        }
        finally { release.Set(); }
        Done(session.Submit(3)); AssertEx.Equal(2, session.Snapshot.CachedTokenCount);
    }
    private static void RunningTimeout(TestContext test)
    {
        ManualClock clock = new(); using Host h = new(test, One, clock); using ManualResetEventSlim entered = new(), release = new();
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((context, _) => { Fill(context, 1); entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); })), Cached);
        try
        {
            var task = s.Submit(1, new() { Timeout = TimeSpan.FromSeconds(5) }); Wait(entered); clock.Advance(TimeSpan.FromSeconds(5));
            AssertEx.True(!task.Completion.IsCompleted && task.Snapshot.CancellationRequested); release.Set();
            AssertEx.Equal(InferenceFailureReason.Timeout, Done(task, InferenceTaskStatus.TimedOut).Error!.Reason); AssertEx.Equal(0, s.Snapshot.CachedTokenCount);
        }
        finally { release.Set(); }
    }
    private static void Failures(TestContext test)
    {
        using Host h = new(test, One); int disposed = 0;
        Program p = new(input => input switch
        {
            1 => throw new InvalidOperationException("create-original"),
            2 => new Operation((context, _) => { Fill(context, 2); throw new InvalidOperationException("step-original"); }, () => { disposed++; throw new Exception("dispose-secondary"); }),
            3 => new Operation((context, _) => { Fill(context, 3); return InferenceStep<int>.Complete(3); }, () => { disposed++; throw new Exception("dispose-original"); }),
            _ => new Operation((context, _) => { Fill(context, input); return InferenceStep<int>.Complete(input); }, () => disposed++)
        });
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, p, Cached);
        AssertEx.Equal("create-original", Done(s.Submit(1), InferenceTaskStatus.Failed).Error!.Message);
        AssertEx.Equal("step-original", Done(s.Submit(2), InferenceTaskStatus.Failed).Error!.Message);
        AssertEx.Equal("dispose-original", Done(s.Submit(3), InferenceTaskStatus.Failed).Error!.Message);
        AssertEx.Equal(0L, s.Snapshot.Revision); AssertEx.Equal(0, s.Snapshot.CachedTokenCount); Done(s.Submit(4)); AssertEx.Equal(3, disposed);
    }
    private static void StreamFull(TestContext test)
    {
        using Host h = new(test, One with { StreamBufferCapacity = 1 });
        Program p = new(_ => { int n = 0; return new Operation((context, _) => { Fill(context, ++n); return InferenceStep<int>.Yield("x"); }); });
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, p, Cached); var task = s.Submit(1, new() { Streaming = true });
        AssertEx.Equal(InferenceFailureReason.SlowConsumer, Done(task, InferenceTaskStatus.Failed).Error!.Reason);
        var events = Events(task); AssertEx.Equal(2, events.Count); AssertEx.True(!events[0].IsTerminal && events[1].IsTerminal);
        AssertEx.True(events.All(e => e.TaskId == task.TaskId && e.SessionId == s.SessionId && e.SequenceId == s.SequenceId));
        AssertEx.True(events.Select(e => e.EventIndex).SequenceEqual([0L, 1L])); AssertEx.Equal(0, s.Snapshot.CachedTokenCount); AssertEx.Equal(0, h.Budget.CpuScheduler.ActiveCompute);
    }
    private static void DeltaLimit(TestContext test)
    {
        using Host h = new(test, One with { MaxDeltaChars = 2, StreamBufferCapacity = 0 });
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((context, _) => { Fill(context, 1); return InferenceStep<int>.Complete(1, "long"); })), Cached);
        var task = s.Submit(1, new() { Streaming = true }); AssertEx.Equal(InferenceFailureReason.DeltaTooLarge, Done(task, InferenceTaskStatus.Failed).Error!.Reason);
        AssertEx.True(Events(task).Single().IsTerminal); AssertEx.Equal(0, s.Snapshot.CachedTokenCount);
        var plain = s.Submit(1); Done(plain); AssertEx.Equal(0, Events(plain).Count); AssertEx.Equal(1, s.Snapshot.CachedTokenCount);
    }
    private static void StreamTotals(TestContext test)
    {
        foreach (var options in new[] { One with { MaxEventsPerTask = 1 }, One with { MaxStreamCharsPerTask = 1 } })
        {
            using Host h = new(test, options);
            var s = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((_, _) => InferenceStep<int>.Yield("x"))));
            var task = s.Submit(1, new() { Streaming = true }); AssertEx.Equal(InferenceFailureReason.ResourceLimit, Done(task, InferenceTaskStatus.Failed).Error!.Reason);
            AssertEx.Equal(2, Events(task).Count);
        }
    }
    private static void CancelCommit(TestContext test)
    {
        using Host h = new(test, One); using ManualResetEventSlim disposing = new(), release = new();
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((context, _) => { Fill(context, 1); return InferenceStep<int>.Complete(1); }, () => { disposing.Set(); Wait(release); })), Cached);
        try { var task = s.Submit(1); Wait(disposing); AssertEx.True(task.Cancel()); release.Set(); Done(task, InferenceTaskStatus.Cancelled); AssertEx.Equal(0, s.Snapshot.CachedTokenCount); }
        finally { release.Set(); }
        var ok = s.Submit(1); Done(ok); AssertEx.True(!ok.Cancel() && !h.Runtime.Cancel(ok.TaskId)); AssertEx.Equal(1L, s.Snapshot.Revision);
    }
    private static void OwnerClose(TestContext test)
    {
        using Host h = new(test, One); using ManualResetEventSlim entered = new(), release = new();
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((context, _) =>
        {
            entered.Set(); Wait(release); context.WithTensorBytes(0, 0, 1, static (bytes, _) => AssertEx.Equal(1, bytes.Length), 0);
            context.WithConstants<Constants, int>(static (constants, _) => AssertEx.True(!constants.Closed), 0);
            return InferenceStep<int>.Complete(1);
        })));
        try
        {
            var task = s.Submit(1); Wait(entered); h.Model.Dispose(); AssertEx.Equal(0, h.Model.MappingDisposeCount);
            Code(() => h.Runtime.CreateSession(h.Model, h.Adapter, Success), EngineError.ModelClosing);
            release.Set(); Done(task); AssertEx.Equal(0, h.Model.MappingDisposeCount); Join(s.DisposeAsync().AsTask()); AssertEx.Equal(1, h.Model.MappingDisposeCount);
        }
        finally { release.Set(); }
    }
    private static void Shutdown(TestContext test)
    {
        using Host h = new(test); using ManualResetEventSlim entered = new(), release = new();
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((context, _) => { Fill(context, 1); entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); })), Cached);
        try
        {
            var task = s.Submit(1); Wait(entered); Task close = s.DisposeAsync().AsTask(); AssertEx.True(!close.IsCompleted);
            Task shutdown = h.Runtime.DisposeAsync().AsTask(); AssertEx.True(!shutdown.IsCompleted && !task.Completion.IsCompleted);
            Code(() => s.Submit(1), EngineError.Disposed); release.Set(); Done(task, InferenceTaskStatus.Cancelled); Join(close); Join(shutdown);
            AssertEx.Equal(0, h.Runtime.SessionCount); AssertEx.Equal(h.ModelBytes, h.Budget.ReservedBytes);
        }
        finally { release.Set(); }
    }
    private static void Reentrancy(TestContext test)
    {
        using Host h = new(test, One); InferenceSession<int, int>? s = null;
        using ManualResetEventSlim entered = new(), release = new();
        Program p = new(_ => new Operation((context, token) =>
        {
            AssertEx.Throws<InvalidOperationException>(() => h.Runtime.DisposeAsync());
            AssertEx.Throws<InvalidOperationException>(() => s!.DisposeAsync());
            token.Register(() => { AssertEx.Throws<InvalidOperationException>(() => s!.DisposeAsync()); throw new Exception("callback-failure"); });
            Fill(context, 1); entered.Set(); Wait(release); return InferenceStep<int>.Complete(1);
        }));
        s = h.Runtime.CreateSession(h.Model, h.Adapter, p, Cached);
        try { var task = s.Submit(1); Wait(entered); AssertEx.True(task.Cancel()); AssertEx.True(!task.Completion.IsCompleted); release.Set(); Done(task, InferenceTaskStatus.Cancelled); }
        finally { release.Set(); }
    }
    private static void IdleCache(TestContext test)
    {
        ManualClock clock = new(); using Host h = new(test, One with { IdleCacheTtl = TimeSpan.FromSeconds(5) }, clock);
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(input => new Operation((context, _) => { Fill(context, input); return InferenceStep<int>.Complete(input); })), Cached);
        Done(s.Submit(1)); long revision = s.Snapshot.Revision; var sequence = s.SequenceId;
        clock.Advance(TimeSpan.FromSeconds(5)); h.Runtime.TrimIdleResources();
        AssertEx.True(s.Snapshot.NeedsContext); AssertEx.Equal(0, s.Snapshot.CachedTokenCount); AssertEx.Equal(revision, s.Snapshot.Revision);
        Code(() => s.Submit(2), EngineError.ContextRequired); Done(s.Submit(2, new() { RebuildCache = true, ExpectedRevision = revision }));
        AssertEx.True(!s.Snapshot.NeedsContext && s.SequenceId == sequence); AssertEx.Equal(revision + 1, s.Snapshot.Revision);
        clock.Advance(TimeSpan.FromSeconds(5)); h.Runtime.TrimIdleResources(); s.ResetSession(); AssertEx.True(!s.Snapshot.NeedsContext && s.SequenceId != sequence); Done(s.Submit(3));
    }
    private static void Expiration(TestContext test)
    {
        ManualClock clock = new(); using Host h = new(test, One with { IdleSessionTtl = TimeSpan.FromSeconds(10), TerminalRecordTtl = TimeSpan.FromSeconds(3) }, clock);
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, Success); var task = s.Submit(1); Done(task); AssertEx.True(h.Runtime.TryGetTask(task.TaskId, out _));
        clock.Advance(TimeSpan.FromSeconds(3)); h.Runtime.TrimIdleResources(); AssertEx.True(!h.Runtime.TryGetTask(task.TaskId, out _)); AssertEx.Equal(0, h.Runtime.TerminalRecordCount);
        clock.Advance(TimeSpan.FromSeconds(7)); h.Runtime.TrimIdleResources(); AssertEx.True(s.Snapshot.Closing); AssertEx.Equal(0, h.Runtime.SessionCount); AssertEx.Equal(0, h.Budget.ActiveSessions);
        Code(() => s.Submit(1), EngineError.Disposed); AssertEx.Equal(1, Done(task).Output);
    }
    private static void TerminalBound(TestContext test)
    {
        using Host h = new(test, One with { MaxTerminalRecords = 2 }); var s = h.Runtime.CreateSession(h.Model, h.Adapter, Success, new() { ConversationId = "conversation" });
        List<InferenceTask<int>> tasks = [];
        for (int i = 0; i < 4; i++) { var task = s.Submit(i, new() { RequestId = "same" }); tasks.Add(task); Done(task); }
        AssertEx.True(tasks.Select(x => x.TaskId).Distinct().Count() == 4); AssertEx.Equal(2, h.Runtime.TerminalRecordCount);
        AssertEx.True(!h.Runtime.TryGetTask(tasks[0].TaskId, out _) && h.Runtime.TryGetTask(tasks[3].TaskId, out _));
        AssertEx.Equal("conversation", tasks[3].Snapshot.ConversationId!); AssertEx.Equal("same", tasks[3].Snapshot.RequestId!);
        AssertEx.Throws<ArgumentException>(() => s.Submit(1, new() { RequestId = new string('a', 129) }));
    }
    private static void ScopeSurface(TestContext test)
    {
        using Host h = new(test, One);
        Program p = new(_ => { int step = 0; return new Operation((context, _) =>
        {
            context.WithWorkspace(0, 32, static (bytes, _) => { AssertEx.True(bytes.ToArray().All(b => b == 0)); bytes.Fill(55); }, 0);
            return ++step == 1 ? InferenceStep<int>.Yield() : InferenceStep<int>.Complete(1);
        }); });
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, p); Done(s.Submit(1)); Done(s.Submit(2));
        AssertEx.True(typeof(InferenceContext).IsByRefLike && typeof(InferenceCache).IsByRefLike);
        AssertEx.True(!typeof(InferenceCache).GetMethods().Any(m => m.Name is "Commit" or "Dispose"));
        AssertEx.True(!typeof(InferenceContext).GetProperties().Any(p => p.PropertyType == typeof(ModelLease) || p.PropertyType == typeof(MemoryReservation) || p.PropertyType.IsPointer));
        // Internal lifetime seam proves a copied facade cannot be revived by a subsequent step.
        MemoryReservation allowance = h.Budget.Reserve(4096);
        var work = new InferenceWork<int, int>(h.Runtime, s, 1, 0, false, 0, allowance, new(), h.Runtime.Clock.GetUtcNow());
        var scope = new InferenceScope(work, s, []); InferenceContext expired = new(scope); scope.Active = false;
        bool rejected = false; try { _ = expired.TaskId; } catch (InvalidOperationException) { rejected = true; }
        AssertEx.True(rejected); work.Stop.Dispose(); allowance.Dispose();
    }
    private static void WorkspaceReuse(TestContext test)
    {
        using Host h = new(test, One);
        using ManualResetEventSlim entered = new(), release = new();
        Program p = new(input =>
        {
            int step = 0;
            return new Operation((context, _) =>
            {
                step++;
                byte expected = input switch { 1 when step == 2 => 11, 1 when step == 3 => 22, 2 when step == 2 => 44, _ => 0 };
                byte fill = input switch { 1 => step == 1 ? (byte)11 : step == 2 ? (byte)22 : (byte)33,
                    2 => step == 1 ? (byte)44 : (byte)45, 3 => 66, _ => 77 };
                context.WithWorkspace(0, 32, static (bytes, state) =>
                {
                    AssertEx.True(bytes.ToArray().All(value => value == state.Expected));
                    bytes.Fill(state.Fill);
                }, (Expected: expected, Fill: fill));
                if (input == 2 && step == 2) throw new InvalidOperationException("reuse-failure");
                if (input == 3) { entered.Set(); Wait(release); return InferenceStep<int>.Yield(); }
                if (input == 4) return InferenceStep<int>.Complete(4);
                return (input == 1 && step < 3) || (input == 2 && step == 1)
                    ? InferenceStep<int>.Yield() : InferenceStep<int>.Complete(input);
            });
        }) { Reuse = true };
        var session = h.Runtime.CreateSession(h.Model, h.Adapter, p);
        Done(session.Submit(1));
        AssertEx.Equal("reuse-failure", Done(session.Submit(2), InferenceTaskStatus.Failed).Error!.Message);
        try
        {
            var cancelled = session.Submit(3); Wait(entered); AssertEx.True(cancelled.Cancel()); release.Set();
            Done(cancelled, InferenceTaskStatus.Cancelled);
        }
        finally { release.Set(); }
        AssertEx.Equal(4, Done(session.Submit(4)).Output);
    }
    private static void ScratchBudget(TestContext test)
    {
        using Host h = new(test, One); Program p = new(input => new Operation((context, _) => { Fill(context, input); return InferenceStep<int>.Complete(input); })) { Scratch = 1_000_000 };
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, p, Cached);
        using (MemoryReservation pressure = h.Budget.Reserve(h.Budget.CapacityBytes - h.Budget.ReservedBytes - 10_000))
        { AssertEx.Equal(EngineError.BudgetExceeded, AssertEx.Throws<EngineException>(() => s.Submit(1)).Code); AssertEx.Equal(0, p.Creates); AssertEx.True(!s.Snapshot.Busy); AssertEx.Equal(0, s.Snapshot.CachedTokenCount); }
        Done(s.Submit(2)); AssertEx.Equal(1, s.Snapshot.CachedTokenCount);
    }
    private static void WakeBound(TestContext test)
    {
        using Host h = new(test, One with { MaxQueuedTasks = 3 }); using ManualResetEventSlim entered = new(), release = new();
        var a = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((_, _) => { entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); })));
        var b = h.Runtime.CreateSession(h.Model, h.Adapter, Success); var c = h.Runtime.CreateSession(h.Model, h.Adapter, Success);
        try
        {
            var running = a.Submit(1); Wait(entered);
            for (int i = 0; i < 100; i++) { var task = b.Submit(2); task.Cancel(); Done(task, InferenceTaskStatus.Cancelled); }
            var second = b.Submit(2); var third = c.Submit(3); release.Set(); Done(running); Done(second); Done(third);
        }
        finally { release.Set(); }
    }

    private static void FailedRebuild(TestContext test)
    {
        ManualClock clock = new(); using Host h = new(test, One with { IdleCacheTtl = TimeSpan.FromSeconds(5) }, clock);
        using ManualResetEventSlim entered = new(), release = new();
        Program p = new(input => new Operation((context, _) =>
        {
            Fill(context, input); if (input == 2) throw new InvalidOperationException("failed rebuild");
            if (input == 3) { entered.Set(); Wait(release); }
            return InferenceStep<int>.Complete(input);
        }));
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, p, Cached); Done(s.Submit(1));
        clock.Advance(TimeSpan.FromSeconds(5)); h.Runtime.TrimIdleResources();
        Done(s.Submit(2, new() { RebuildCache = true }), InferenceTaskStatus.Failed); AssertEx.True(s.Snapshot.NeedsContext);
        try
        {
            var task = s.Submit(3, new() { RebuildCache = true }); Wait(entered);
            clock.Advance(TimeSpan.FromSeconds(10)); h.Runtime.TrimIdleResources(); AssertEx.True(s.Snapshot.Busy);
            task.Cancel(); release.Set(); Done(task, InferenceTaskStatus.Cancelled); AssertEx.True(s.Snapshot.NeedsContext);
        }
        finally { release.Set(); }
        Code(() => s.Submit(4), EngineError.ContextRequired); Done(s.Submit(4, new() { RebuildCache = true })); AssertEx.True(!s.Snapshot.NeedsContext);
    }
    private static void CpuAdmission(TestContext test)
    {
        using Host h = new(test, One, cpus: 1); using ManualResetEventSlim held = new(), release = new();
        Task blocker = Task.Run(() => h.Budget.CpuScheduler.Execute(_ => { held.Set(); Wait(release); })); Wait(held);
        Program p = Success; var s = h.Runtime.CreateSession(h.Model, h.Adapter, p);
        try
        {
            var task = s.Submit(1);
            AssertEx.True(SpinWait.SpinUntil(() => h.Budget.CpuScheduler.QueuedOperations == 1, Watchdog));
            AssertEx.Equal(0, p.Creates); AssertEx.True(!task.Completion.IsCompleted); task.Cancel();
            Done(task, InferenceTaskStatus.Cancelled); AssertEx.Equal(0, p.Creates);
        }
        finally { release.Set(); Join(blocker); }
    }
    private static void QueuedTimeout(TestContext test)
    {
        ManualClock clock = new(); using Host h = new(test, One, clock); using ManualResetEventSlim entered = new(), release = new();
        var a = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((_, _) => { entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); })));
        Program p = Success; var b = h.Runtime.CreateSession(h.Model, h.Adapter, p, Cached);
        try
        {
            var running = a.Submit(1); Wait(entered); var queued = b.Submit(2, new() { Streaming = true, Timeout = TimeSpan.FromSeconds(1) });
            clock.Advance(TimeSpan.FromSeconds(1)); Done(queued, InferenceTaskStatus.TimedOut); AssertEx.Equal(0, p.Creates); AssertEx.True(Events(queued).Single().IsTerminal);
            AssertEx.True(!running.Completion.IsCompleted); release.Set(); Done(running);
        }
        finally { release.Set(); }
    }
    private sealed class UnfriendlyException(Action callback) : Exception
    {
        public override string Message { get { callback(); throw new Exception("diagnostics getter failed"); } }
    }
    private static void HostileException(TestContext test)
    {
        using Host h = new(test, One); int diagnostics = 0;
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(input => new Operation((_, _) =>
        {
            if (input == 1) throw new UnfriendlyException(() => { Interlocked.Increment(ref diagnostics); AssertEx.Throws<InvalidOperationException>(() => h.Runtime.DisposeAsync()); });
            return InferenceStep<int>.Complete(input);
        })));
        var result = Done(s.Submit(1), InferenceTaskStatus.Failed); AssertEx.True(result.Error!.Message.Contains("unavailable")); AssertEx.Equal(1, diagnostics); Done(s.Submit(2));
    }
    private static void DescendantContext(TestContext test)
    {
        using Host h = new(test, One); using ManualResetEventSlim release = new(); Task? child = null;
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((_, _) =>
        {
            child = Task.Run(() => { Wait(release); Join(h.Runtime.DisposeAsync().AsTask()); });
            return InferenceStep<int>.Complete(1);
        })));
        try { Done(s.Submit(1)); release.Set(); Join(child!); }
        finally { release.Set(); }
    }
    private static void CancellationCallbackJoin(TestContext test)
    {
        using Host h = new(test, One); using ManualResetEventSlim entered = new(), stepRelease = new(), stepExited = new(), callbackEntered = new(), callbackRelease = new();
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((context, token) =>
        {
            Fill(context, 1);
            token.Register(() => { callbackEntered.Set(); Wait(callbackRelease); });
            entered.Set(); Wait(stepRelease); stepExited.Set(); return InferenceStep<int>.Complete(1);
        })), Cached);
        Task? cancel = null;
        try
        {
            var task = s.Submit(1); Wait(entered); cancel = Task.Run(() => task.Cancel()); Wait(callbackEntered);
            stepRelease.Set(); Wait(stepExited);
            AssertEx.True(!task.Completion.IsCompleted && s.Snapshot.Busy);
            callbackRelease.Set(); Join(cancel); Done(task, InferenceTaskStatus.Cancelled); AssertEx.Equal(0, s.Snapshot.CachedTokenCount);
        }
        finally { stepRelease.Set(); callbackRelease.Set(); if (cancel is not null) Join(cancel); }
    }
    private static void CancelDuringDisposal(TestContext test)
    {
        using Host h = new(test, One); using ManualResetEventSlim disposing = new(), release = new();
        int disposingFlag = 0, callbacks = 0, overlappingCallbacks = 0;
        var s = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((context, token) =>
        {
            token.Register(() =>
            {
                Interlocked.Increment(ref callbacks);
                if (Volatile.Read(ref disposingFlag) != 0) Interlocked.Increment(ref overlappingCallbacks);
            });
            Fill(context, 1); return InferenceStep<int>.Complete(1);
        }, () => { Volatile.Write(ref disposingFlag, 1); disposing.Set(); Wait(release); })), Cached);
        try
        {
            var task = s.Submit(1); Wait(disposing); AssertEx.True(task.Cancel());
            AssertEx.True(task.Snapshot.CancellationRequested && !task.Completion.IsCompleted);
            AssertEx.Equal(0, Volatile.Read(ref callbacks)); AssertEx.Equal(0, Volatile.Read(ref overlappingCallbacks));
            release.Set(); Done(task, InferenceTaskStatus.Cancelled);
            AssertEx.Equal(0, s.Snapshot.CachedTokenCount); AssertEx.Equal(0L, s.Snapshot.Revision);
            AssertEx.Equal(0, Volatile.Read(ref callbacks)); AssertEx.Equal(0, Volatile.Read(ref overlappingCallbacks));
        }
        finally { release.Set(); }
    }
    private sealed class BlockingConstants(ManualResetEventSlim entered, ManualResetEventSlim release) : LoadedModelConstants
    {
        internal int Disposals;
        internal Action? Callback;
        public override void Dispose() { Interlocked.Increment(ref Disposals); Callback?.Invoke(); entered.Set(); Wait(release); }
    }
    private sealed class BlockingAdapter(BlockingConstants constants) : ModelAdapter<Profile, BlockingConstants>("maomijev", 262144, 8)
    {
        protected override Profile Validate(ModelValidationContext context, CancellationToken cancellationToken) => new(context.Document.Tensors);
        protected override BlockingConstants BuildConstants(Profile profile, ModelLoadContext context, CancellationToken cancellationToken) => constants;
    }
    private static void PhysicalReleaseJoin(TestContext test)
    {
        foreach (bool trim in new[] { false, true })
        {
            using ManualResetEventSlim entered = new(), release = new();
            ManualClock clock = new(); MemoryBudget budget = new(64 * 1024 * 1024, 16);
            BlockingConstants constants = new(entered, release); BlockingAdapter adapter = new(constants);
            using LoadedModel model = new ModelLoader(new() { MaxSessions = 16 }, budget, new(adapter)).Load(test.GetFixturePath("jev/maomi-jev-reference.gguf"));
            InferenceRuntime runtime = new(budget, One with { IdleSessionTtl = TimeSpan.FromSeconds(1) }, clock);
            var session = runtime.CreateSession(model, adapter, Success); model.Dispose();
            Task? releaseTask = null, shutdown = null;
            try
            {
                if (trim) { clock.Advance(TimeSpan.FromSeconds(1)); releaseTask = Task.Run(runtime.TrimIdleResources); }
                else releaseTask = Task.Run(() => Join(session.DisposeAsync().AsTask()));
                Wait(entered);
                // The releasing session must remain in shutdown's ownership set while constants.Dispose is blocked.
                AssertEx.Equal(1, runtime.SessionCount); AssertEx.True(session.Snapshot.Closing);
                shutdown = runtime.DisposeAsync().AsTask(); AssertEx.True(!shutdown.IsCompleted && !releaseTask.IsCompleted);
                AssertEx.Equal(0, model.MappingDisposeCount); AssertEx.True(budget.ReservedBytes > 0);
                release.Set(); Join(releaseTask); Join(shutdown);
                AssertEx.Equal(1, constants.Disposals); AssertEx.Equal(1, model.MappingDisposeCount);
                AssertEx.Equal(0, runtime.SessionCount); AssertEx.Equal(0, budget.ActiveSessions); AssertEx.Equal(0L, budget.ReservedBytes);
                bool usable = false; budget.CpuScheduler.Execute(_ => usable = true); AssertEx.True(usable);
            }
            finally
            {
                release.Set(); if (releaseTask is not null) Join(releaseTask); if (shutdown is not null) Join(shutdown);
                Join(runtime.DisposeAsync().AsTask()); budget.CpuScheduler.Dispose();
            }
        }
    }
    private static void ReleaseReentrancy(TestContext test)
    {
        using ManualResetEventSlim entered = new(), release = new(true), childRelease = new();
        MemoryBudget budget = new(64 * 1024 * 1024, 16); BlockingConstants aConstants = new(entered, release), bConstants = new(entered, release);
        BlockingAdapter aAdapter = new(aConstants), bAdapter = new(bConstants);
        ModelLoader aLoader = new(new() { MaxSessions = 16 }, budget, new(aAdapter));
        ModelLoader bLoader = new(new() { MaxSessions = 16 }, budget, new(bAdapter));
        using LoadedModel aModel = aLoader.Load(test.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using LoadedModel bModel = bLoader.Load(test.GetFixturePath("jev/maomi-jev-reference.gguf"));
        InferenceRuntime runtime = new(budget, One);
        var a = runtime.CreateSession(aModel, aAdapter, Success); var b = runtime.CreateSession(bModel, bAdapter, Success);
        Task? descendant = null;
        aConstants.Callback = () =>
        {
            AssertEx.Throws<InvalidOperationException>(() => a.DisposeAsync());
            AssertEx.Throws<InvalidOperationException>(() => runtime.DisposeAsync());
            Join(b.DisposeAsync().AsTask());
            descendant = Task.Run(() => { Wait(childRelease); Join(runtime.DisposeAsync().AsTask()); });
        };
        bConstants.Callback = () =>
        {
            // Nested release must also reject waiting on its still-active ancestor.
            AssertEx.Throws<InvalidOperationException>(() => a.DisposeAsync());
            AssertEx.Throws<InvalidOperationException>(() => b.DisposeAsync());
            AssertEx.Throws<InvalidOperationException>(() => runtime.DisposeAsync());
        };
        aModel.Dispose(); bModel.Dispose();
        try
        {
            Join(a.DisposeAsync().AsTask()); AssertEx.Equal(1, aConstants.Disposals); AssertEx.Equal(1, bConstants.Disposals);
            childRelease.Set(); Join(descendant!); AssertEx.Equal(0L, budget.ReservedBytes); AssertEx.Equal(0, budget.ActiveSessions);
        }
        finally { childRelease.Set(); Join(runtime.DisposeAsync().AsTask()); budget.CpuScheduler.Dispose(); }
    }
    private sealed class AdvancingClock : TimeProvider
    {
        private long _ticks;
        internal TimeSpan LastDue;
        internal int TimerCalls;
        public override DateTimeOffset GetUtcNow() => DateTimeOffset.UnixEpoch + TimeSpan.FromTicks(Interlocked.Add(ref _ticks, TimeSpan.FromMilliseconds(4).Ticks));
        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        {
            if (dueTime < TimeSpan.Zero) throw new ArgumentOutOfRangeException(nameof(dueTime));
            LastDue = dueTime; TimerCalls++; return new PassiveTimer();
        }
        private sealed class PassiveTimer : ITimer
        {
            public bool Change(TimeSpan dueTime, TimeSpan period) => true;
            public void Dispose() { }
            public ValueTask DisposeAsync() => ValueTask.CompletedTask;
        }
    }
    private static void TimerDueRace(TestContext test)
    {
        AdvancingClock clock = new(); using Host h = new(test, One, clock); using ManualResetEventSlim entered = new(), release = new();
        var a = h.Runtime.CreateSession(h.Model, h.Adapter, new Program(_ => new Operation((_, _) => { entered.Set(); Wait(release); return InferenceStep<int>.Complete(1); })));
        var b = h.Runtime.CreateSession(h.Model, h.Adapter, Success);
        try
        {
            var running = a.Submit(1); Wait(entered); var timed = b.Submit(2, new() { Timeout = TimeSpan.FromMilliseconds(9) });
            AssertEx.Equal(1, clock.TimerCalls); AssertEx.Equal(TimeSpan.FromMilliseconds(1), clock.LastDue);
            release.Set(); Done(running); AssertEx.Equal(InferenceFailureReason.Timeout, Done(timed, InferenceTaskStatus.TimedOut).Error!.Reason);
        }
        finally { release.Set(); }
    }

    private sealed class ThrowingTimerClock : TimeProvider
    {
        internal int Calls;
        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        { Interlocked.Increment(ref Calls); throw new InvalidOperationException("timer-attachment"); }
    }
    private sealed class ManualClock : TimeProvider
    {
        private readonly object _gate = new();
        private DateTimeOffset _now = new(2026, 12, 9, 0, 0, 0, TimeSpan.Zero);
        private readonly List<ManualTimer> _timers = [];
        public override DateTimeOffset GetUtcNow() { lock (_gate) return _now; }
        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        {
            lock (_gate) { ManualTimer timer = new(this, callback, state); _timers.Add(timer); timer.Change(dueTime, period); return timer; }
        }
        internal void Advance(TimeSpan duration)
        {
            List<ManualTimer> fire;
            lock (_gate) { _now += duration; fire = _timers.Where(t => t.Due is { } due && due <= _now).ToList(); foreach (var timer in fire) timer.Due = null; }
            foreach (var timer in fire) timer.Fire();
        }
        private sealed class ManualTimer(ManualClock clock, TimerCallback callback, object? state) : ITimer
        {
            internal DateTimeOffset? Due;
            private bool _disposed;
            public bool Change(TimeSpan dueTime, TimeSpan period) { lock (clock._gate) { if (_disposed) return false; Due = dueTime == Timeout.InfiniteTimeSpan ? null : clock._now + dueTime; return true; } }
            internal void Fire() { lock (clock._gate) { if (_disposed) return; } callback(state); }
            public void Dispose() { lock (clock._gate) { _disposed = true; Due = null; clock._timers.Remove(this); } }
            public ValueTask DisposeAsync() { Dispose(); return ValueTask.CompletedTask; }
        }
    }
}
