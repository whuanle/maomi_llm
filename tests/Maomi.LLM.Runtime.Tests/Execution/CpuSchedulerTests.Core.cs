using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Tests.Execution;

internal static partial class CpuSchedulerTests
{
    internal static IReadOnlyList<TestCase> Core { get; } = [new("shared-permits-1-2-4-and-bounded-queue", Permits), new("queued-cancel-no-permit-leak", QueuedCancel), new("queued-order-after-cancellation-and-reentry", WaiterOrder), new("queued-window-replaces-cancelled-tickets", WaiterWindow), new("running-cancel-joins-managed-workers", RunningCancel), new("worker-failure-wins-derived-cancel-and-joins", WorkerFailure), new("child-admission-failure-cancels-caller-and-joins", AdmissionFailure), new("bounded-admission-before-task-creation-and-dispose", PreLaunchAdmission), new("cancel-before-launch-releases-operation-admission", PreLaunchCancel), new("dispose-drains-complete-partition-operation", ParallelDrain), new("dispose-closes-and-drains-exactly-once", Drain), new("nested-parallel-exception-and-cancel-recovery", Nested)];
    private static void Permits(TestContext _)
    {
        foreach (int capacity in new[] { 1, 2, 4 })
        {
            using CpuScheduler scheduler = new(capacity, 1); using CountdownEvent entered = new(capacity); using ManualResetEventSlim release = new();
            Task[] active = Enumerable.Range(0, capacity).Select(_ => Start(() => scheduler.Execute(_ => { entered.Signal(); AssertEx.True(release.Wait(TimeSpan.FromSeconds(10))); }))).ToArray();
            Task? queued = null;
            try
            {
                AssertEx.True(entered.Wait(TimeSpan.FromSeconds(10))); AssertEx.Equal(capacity, scheduler.ActiveCompute);
                queued = Start(() => scheduler.Execute(_ => { })); Wait(() => scheduler.QueuedOperations == 1);
                AssertEx.Equal(EngineError.BudgetExceeded, AssertEx.Throws<EngineException>(() => scheduler.Execute(_ => { })).Code);
                AssertEx.Equal(capacity, scheduler.HighWaterCompute);
            }
            finally { release.Set(); foreach (Task task in active) Join(task); if (queued is not null) Join(queued); }
            AssertEx.Equal(0, scheduler.ActiveCompute); AssertEx.Equal(0, scheduler.QueuedOperations);
        }
    }
    private static void QueuedCancel(TestContext _)
    {
        using CpuScheduler scheduler = new(); using ManualResetEventSlim entered = new(), release = new(); using CancellationTokenSource source = new();
        Task owner = Start(() => scheduler.Execute(_ => { entered.Set(); release.Wait(); })); Task? waiter = null;
        try
        {
            AssertEx.True(entered.Wait(TimeSpan.FromSeconds(10)));
            waiter = Start(() => AssertEx.Throws<OperationCanceledException>(() => scheduler.Execute(_ => throw new TestFailureException("Cancelled queued work ran."), source.Token)));
            Wait(() => scheduler.QueuedOperations == 1); source.Cancel(); Join(waiter); AssertEx.Equal(0, scheduler.QueuedOperations); AssertEx.Equal(1, scheduler.ActiveCompute);
        }
        finally { release.Set(); Join(owner); if (waiter is not null) Join(waiter); }
        scheduler.Execute(_ => { }); AssertEx.Equal(0, scheduler.ActiveCompute);
    }
    private static void WaiterOrder(TestContext _)
    {
        using CpuScheduler scheduler = new(1, 5);
        foreach (int cancelled in new[] { 0, 2, 4 })
        {
            using CancellationTokenSource source = new();
            var order = new List<int>();
            var tasks = new List<Task>();
            scheduler.Execute(token =>
            {
                for (int i = 0; i < 5; i++)
                {
                    int id = i;
                    tasks.Add(Start(() =>
                    {
                        if (id == cancelled)
                            AssertEx.Throws<OperationCanceledException>(() => scheduler.Execute(ct => order.Add(id), source.Token));
                        else scheduler.Execute(ct => order.Add(id));
                    }));
                    Wait(() => scheduler.QueuedOperations == id + 1);
                }
                source.Cancel();
                Join(tasks[cancelled]);
                AssertEx.Equal(4, scheduler.QueuedOperations);
                // A nested call uses the caller's current permit, even with waiters.
                scheduler.Execute(ct => AssertEx.Equal(1, scheduler.ActiveCompute));
            });
            scheduler.Execute(ct => order.Add(5));
            foreach (var task in tasks) Join(task);
            AssertEx.True(order.SequenceEqual(Enumerable.Range(0, 6).Where(i => i != cancelled)));
            AssertEx.Equal(0, scheduler.QueuedOperations);
            AssertEx.Equal(0, scheduler.ActiveCompute);
        }
    }

    private static void WaiterWindow(TestContext context)
    {
        using var scheduler = new CpuScheduler(2, 5);
        using var owners = new CountdownEvent(2);
        using var release = new ManualResetEventSlim();
        using var admitted = new CountdownEvent(2);
        using var resume = new ManualResetEventSlim();
        using var cancellation = new CancellationTokenSource();
        var tasks = new List<Task>();
        int started = 0;
        try
        {
            for (int i = 0; i < 2; i++)
                tasks.Add(Start(() => scheduler.Execute(_ => { owners.Signal(); release.Wait(); })));
            AssertEx.True(owners.Wait(TimeSpan.FromSeconds(10)));
            for (int i = 0; i < 5; i++)
            {
                int id = i;
                tasks.Add(Start(() =>
                {
                    if (id == 1)
                    {
                        AssertEx.Throws<OperationCanceledException>(() =>
                            scheduler.Execute(_ => throw new TestFailureException("Cancelled ticket ran."), cancellation.Token));
                        return;
                    }
                    scheduler.Execute(_ =>
                    {
                        Interlocked.Or(ref started, 1 << id);
                        if (id is 0 or 2) admitted.Signal();
                        resume.Wait();
                    });
                }));
                Wait(() => scheduler.QueuedOperations == id + 1);
            }
            cancellation.Cancel();
            Wait(() => scheduler.QueuedOperations == 4);
            release.Set();
            AssertEx.True(admitted.Wait(TimeSpan.FromSeconds(10)));
            AssertEx.Equal(0b00101, Volatile.Read(ref started));
            AssertEx.Equal(2, scheduler.ActiveCompute);
            AssertEx.Equal(2, scheduler.QueuedOperations);
            AssertEx.True(!scheduler.TryExecuteSpare(() => throw new TestFailureException("Skipped a ticket.")));
        }
        finally
        {
            release.Set();
            resume.Set();
            foreach (var task in tasks) Join(task);
        }
        AssertEx.Equal(0b11101, started);
        AssertEx.Equal(2, scheduler.HighWaterCompute);
        AssertEx.Equal(0, scheduler.ActiveCompute);
        AssertEx.Equal(0, scheduler.QueuedOperations);
    }

    private static void RunningCancel(TestContext _)
    {
        using CpuScheduler scheduler = new(2); using CountdownEvent entered = new(2); using ManualResetEventSlim release = new(); using CancellationTokenSource source = new(); int completed = 0;
        Task run = Start(() => AssertEx.Throws<OperationCanceledException>(() => scheduler.ParallelFor(2, 2, (start, end, token) => { entered.Signal(); release.Wait(); Interlocked.Increment(ref completed); token.ThrowIfCancellationRequested(); }, source.Token)));
        try { AssertEx.True(entered.Wait(TimeSpan.FromSeconds(10))); source.Cancel(); AssertEx.True(!run.IsCompleted, "Cancel returned before blocked workers finished."); AssertEx.Equal(2, scheduler.ActiveCompute); }
        finally { release.Set(); Join(run); }
        AssertEx.Equal(2, completed); AssertEx.Equal(0, scheduler.ActiveCompute);
    }
    private static void WorkerFailure(TestContext _)
    {
        using CpuScheduler scheduler = new(2); using CountdownEvent entered = new(2); using ManualResetEventSlim cleanupBlocked = new(), release = new();
        Task operation = Start(() =>
        {
            InvalidOperationException error = AssertEx.Throws<InvalidOperationException>(() => scheduler.ParallelFor(2, 2, (start, end, token) =>
            {
                entered.Signal(); AssertEx.True(entered.Wait(TimeSpan.FromSeconds(10)));
                if (start == 1) throw new InvalidOperationException("original-worker-failure");
                AssertEx.True(token.WaitHandle.WaitOne(TimeSpan.FromSeconds(10)));
                try { token.ThrowIfCancellationRequested(); }
                finally { cleanupBlocked.Set(); AssertEx.True(release.Wait(TimeSpan.FromSeconds(10))); }
            }));
            AssertEx.Equal("original-worker-failure", error.Message);
        });
        // Cancellation wakes the caller before the failing worker necessarily exits its finally.
        // Wait for that permit release while the caller is still held in cleanup.
        try { AssertEx.True(cleanupBlocked.Wait(TimeSpan.FromSeconds(10))); AssertEx.True(!operation.IsCompleted); Wait(() => scheduler.ActiveCompute == 1); AssertEx.Equal(1, scheduler.ActiveCompute); }
        finally { release.Set(); Join(operation); }
        AssertEx.Equal(0, scheduler.ActiveCompute); AssertEx.Equal(0, scheduler.QueuedOperations); scheduler.Execute(_ => { });
    }
    private static void AdmissionFailure(TestContext _)
    {
        using ManualResetEventSlim ownerEntered = new(), releaseOwner = new(), callerEntered = new(), callerCancelled = new(), releaseCleanup = new();
        using CpuScheduler scheduler = new(2, 0, null, index => { if (index == 1) AssertEx.True(callerEntered.Wait(TimeSpan.FromSeconds(10))); });
        Task owner = Start(() => scheduler.Execute(_ => { ownerEntered.Set(); releaseOwner.Wait(); })); Task? operation = null;
        try
        {
            AssertEx.True(ownerEntered.Wait(TimeSpan.FromSeconds(10)));
            operation = Start(() => AssertEx.Equal(EngineError.BudgetExceeded, AssertEx.Throws<EngineException>(() => scheduler.ParallelFor(2, 2, (start, end, token) =>
            {
                AssertEx.Equal(0, start); callerEntered.Set();
                AssertEx.True(token.WaitHandle.WaitOne(TimeSpan.FromSeconds(10)), "Child admission failure did not cancel the active caller.");
                try { token.ThrowIfCancellationRequested(); }
                finally { callerCancelled.Set(); AssertEx.True(releaseCleanup.Wait(TimeSpan.FromSeconds(10))); }
            })).Code));
            AssertEx.True(callerCancelled.Wait(TimeSpan.FromSeconds(10))); AssertEx.True(!operation.IsCompleted); AssertEx.Equal(2, scheduler.ActiveCompute); AssertEx.Equal(1, scheduler.ParallelOperations); AssertEx.Equal(0, scheduler.QueuedOperations);
            releaseCleanup.Set(); Join(operation); AssertEx.Equal(1, scheduler.ActiveCompute); AssertEx.Equal(0, scheduler.ParallelOperations); AssertEx.Equal(0, scheduler.QueuedOperations);
        }
        finally { releaseCleanup.Set(); releaseOwner.Set(); Join(owner); if (operation is not null) Join(operation); }
        AssertEx.Equal(0, scheduler.ActiveCompute); scheduler.Execute(_ => { });
    }
    private static void PreLaunchAdmission(TestContext _)
    {
        using CountdownEvent admitted = new(2); using ManualResetEventSlim release = new();
        CpuScheduler scheduler = new(2, 0, () => { admitted.Signal(); release.Wait(); });
        int callbacks = 0; Task[] operations = Enumerable.Range(0, 2).Select(_ => Start(() => AssertEx.Equal(EngineError.Disposed, AssertEx.Throws<EngineException>(() => scheduler.ParallelFor(2, 2, (_, _, _) => Interlocked.Increment(ref callbacks))).Code))).ToArray(); Task? disposal = null;
        try
        {
            AssertEx.True(admitted.Wait(TimeSpan.FromSeconds(10))); AssertEx.Equal(2, scheduler.ParallelOperations); AssertEx.Equal(0, scheduler.ActiveCompute); AssertEx.Equal(0, scheduler.QueuedOperations);
            AssertEx.Equal(EngineError.BudgetExceeded, AssertEx.Throws<EngineException>(() => scheduler.ParallelFor(2, 2, (_, _, _) => { })).Code);
            disposal = Start(scheduler.Dispose); Wait(() => scheduler.IsClosing); AssertEx.True(!disposal.IsCompleted, "Dispose ignored admitted, not-yet-launched partition work.");
        }
        finally { release.Set(); foreach (Task task in operations) Join(task); if (disposal is not null) Join(disposal); scheduler.Dispose(); }
        AssertEx.Equal(0, callbacks); AssertEx.Equal(0, scheduler.ParallelOperations); AssertEx.Equal(0, scheduler.ActiveCompute); AssertEx.Equal(0, scheduler.QueuedOperations);
    }
    private static void PreLaunchCancel(TestContext _)
    {
        using ManualResetEventSlim admitted = new(), release = new(); using CancellationTokenSource source = new();
        using CpuScheduler scheduler = new(2, 0, () => { admitted.Set(); release.Wait(); }); int callbacks = 0;
        Task operation = Start(() => AssertEx.Throws<OperationCanceledException>(() => scheduler.ParallelFor(2, 2, (_, _, _) => Interlocked.Increment(ref callbacks), source.Token)));
        try { AssertEx.True(admitted.Wait(TimeSpan.FromSeconds(10))); source.Cancel(); AssertEx.Equal(1, scheduler.ParallelOperations); AssertEx.True(!operation.IsCompleted); }
        finally { release.Set(); Join(operation); }
        AssertEx.Equal(0, callbacks); AssertEx.Equal(0, scheduler.ParallelOperations); AssertEx.Equal(0, scheduler.ActiveCompute); AssertEx.Equal(0, scheduler.QueuedOperations); scheduler.Execute(_ => { });
    }
    private static void ParallelDrain(TestContext _)
    {
        CpuScheduler scheduler = new(2); using CountdownEvent entered = new(2); using ManualResetEventSlim release = new();
        Task operation = Start(() => scheduler.ParallelFor(2, 2, (_, _, _) => { entered.Signal(); release.Wait(); })); Task? disposal = null;
        try
        {
            AssertEx.True(entered.Wait(TimeSpan.FromSeconds(10))); AssertEx.Equal(1, scheduler.ParallelOperations);
            disposal = Start(scheduler.Dispose); Wait(() => scheduler.IsClosing); AssertEx.True(!disposal.IsCompleted);
            AssertEx.Equal(EngineError.Disposed, AssertEx.Throws<EngineException>(() => scheduler.ParallelFor(2, 2, (_, _, _) => { })).Code);
        }
        finally { release.Set(); Join(operation); if (disposal is not null) Join(disposal); scheduler.Dispose(); }
        AssertEx.Equal(0, scheduler.ParallelOperations); AssertEx.Equal(0, scheduler.ActiveCompute); AssertEx.Equal(0, scheduler.QueuedOperations);
    }
    private static void Drain(TestContext _)
    {
        CpuScheduler scheduler = new(); using ManualResetEventSlim entered = new(), release = new();
        Task owner = Start(() => scheduler.Execute(_ => { entered.Set(); release.Wait(); })); Task? closing = null, waiter = null;
        try
        {
            AssertEx.True(entered.Wait(TimeSpan.FromSeconds(10)));
            waiter = Start(() => AssertEx.Equal(EngineError.Disposed, AssertEx.Throws<EngineException>(() => scheduler.Execute(_ => { })).Code)); Wait(() => scheduler.QueuedOperations == 1);
            closing = Start(scheduler.Dispose); Wait(() => scheduler.IsClosing); Join(waiter);
            AssertEx.True(!closing.IsCompleted); AssertEx.Equal(EngineError.Disposed, AssertEx.Throws<EngineException>(() => scheduler.Execute(_ => { })).Code);
        }
        finally { release.Set(); Join(owner); if (waiter is not null) Join(waiter); if (closing is not null) Join(closing); scheduler.Dispose(); }
        AssertEx.Equal(0, scheduler.ActiveCompute); AssertEx.Equal(0, scheduler.QueuedOperations);
    }
    private static void Nested(TestContext _)
    {
        using CpuScheduler scheduler = new(1); int count = 0;
        scheduler.Execute(_ => { scheduler.ParallelFor(37, 4, (start, end, _) => count += end - start); scheduler.Execute(_ => AssertEx.Equal(1, scheduler.ActiveCompute)); AssertEx.Throws<InvalidOperationException>(scheduler.Dispose); });
        AssertEx.Equal(37, count); AssertEx.Equal(1, scheduler.HighWaterCompute);
        Span<int> borrowed = stackalloc int[3];
        scheduler.Execute(borrowed, static (values, _) => { values[0] = 17; }); AssertEx.Equal(17, borrowed[0]);
        AssertEx.Throws<InvalidOperationException>(() => scheduler.Execute(_ => throw new InvalidOperationException("injected")));
        AssertEx.Equal(0, scheduler.ActiveCompute);
        using CancellationTokenSource source = new(); source.Cancel(); AssertEx.Throws<OperationCanceledException>(() => scheduler.Execute(_ => { }, source.Token));
        scheduler.Execute(_ => { });
        using CpuScheduler four = new(4); int[] visits = new int[31]; four.ParallelFor(visits.Length, 4, (start, end, _) => { for (int i = start; i < end; i++) visits[i]++; }); AssertEx.True(visits.All(v => v == 1));
        AssertEx.Throws<InvalidOperationException>(() => four.ParallelFor(31, 4, (_, _, _) => throw new InvalidOperationException("partition")));
        AssertEx.Equal(0, four.ActiveCompute);
    }
    private static Task Start(Action action) => Task.Factory.StartNew(action, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
    private static void Wait(Func<bool> condition) => AssertEx.True(SpinWait.SpinUntil(condition, TimeSpan.FromSeconds(10)), "Timed out waiting for deterministic scheduler checkpoint.");
    private static void Join(Task task) { AssertEx.True(task.Wait(TimeSpan.FromSeconds(10)), "Worker failed to drain."); }
}
