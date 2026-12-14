using Maomi.LLM.Runtime.Models.Jev;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class JevCancellationTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("pre-cancelled-run-preserves-state-and-token", PreCancelled),
        new("before-commit-cancellation-preserves-every-state-byte", BeforeCommit),
        new("after-commit-cancellation-returns-success", AfterCommit),
        new("concurrent-run-reset-copy-refuse-session-busy", Busy),
        new("dispose-waits-and-closes-admission-before-release", DisposeWaits),
        new("checkpoint-exception-restores-operation-gate", HookFailure),
        new("reentrant-dispose-defers-release-until-operation-finally", Reentrant),
        new("closed-model-existing-session-and-disposed-api", ClosedModel),
        new("session-slot-and-workspace-refusal-no-leak", Budget),
        new("session-construction-failure-returns-reserved-lease", ConstructionFailure),
        new("session-create-model-close-races", AdmissionRace),
        new("hundred-load-session-run-close-cycles", Repeated),
    ];

    private static readonly sbyte[] Features = Enumerable.Repeat((sbyte)127, 16).ToArray();

    private static void PreCancelled(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader(); using LoadedModel loaded = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using JevSession session = loaded.CreateJevSession();
        session.Run(Features, "abc"); sbyte[] state = JevSequenceTests.State(session);
        using CancellationTokenSource cancel = new(); cancel.Cancel();
        SessionBudget(loader, loaded, 1);
        var error = AssertEx.Throws<OperationCanceledException>(() => session.Run(Features, "def", cancel.Token));
        SessionBudget(loader, loaded, 1);
        AssertEx.Equal(cancel.Token, error.CancellationToken); JevSequenceTests.Same(state, JevSequenceTests.State(session));
        session.Run(Features, "abc");
        ClosedBudget(loader, loaded, session);
    }

    private static void BeforeCommit(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader(); using LoadedModel loaded = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using BarrierCheckpoint hook = new(JevSessionCheckpoint.BeforeCommit);
        using JevSession session = JevSession.Create(loaded, hook);
        hook.Enabled = false; session.Run(Features, "seed"); hook.Enabled = true;
        sbyte[] old = JevSequenceTests.State(session);
        using (JevSession control = loaded.CreateJevSession())
        {
            control.Run(Features, "seed");
            AssertEx.True(!old.SequenceEqual(control.Run(Features, "abc").NextState), "Cancellation case must have a different prospective state.");
        }
        using CancellationTokenSource cancel = new();
        Task<JevResult> run = Task.Run(() => session.Run(Features, "abc", cancel.Token));
        try
        {
            hook.WaitEntered(); SessionBudget(loader, loaded, 1);
            cancel.Cancel(); SessionBudget(loader, loaded, 1);
        }
        finally { hook.Release.Set(); }
        var error = AssertEx.Throws<OperationCanceledException>(() => run.GetAwaiter().GetResult());
        SessionBudget(loader, loaded, 1);
        AssertEx.Equal(cancel.Token, error.CancellationToken);
        JevSequenceTests.Same(old, JevSequenceTests.State(session));
        hook.Enabled = false; session.Run(Features, "abc");
        ClosedBudget(loader, loaded, session);
    }

    private static void AfterCommit(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader(); using LoadedModel loaded = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using BarrierCheckpoint hook = new(JevSessionCheckpoint.AfterCommit);
        using JevSession session = JevSession.Create(loaded, hook), expected = loaded.CreateJevSession();
        using CancellationTokenSource cancel = new();
        JevResult baseline = expected.Run(Features, "abc");
        expected.Dispose(); SessionBudget(loader, loaded, 1);
        Task<JevResult> run = Task.Run(() => session.Run(Features, "abc", cancel.Token));
        try
        {
            hook.WaitEntered(); SessionBudget(loader, loaded, 1);
            cancel.Cancel(); SessionBudget(loader, loaded, 1);
        }
        finally { hook.Release.Set(); }
        JevResult actual = run.GetAwaiter().GetResult();
        SessionBudget(loader, loaded, 1);
        JevSequenceTests.Same(baseline.NextState, actual.NextState); JevSequenceTests.Same(actual.NextState, JevSequenceTests.State(session));
        ClosedBudget(loader, loaded, session);
    }

    private static void Busy(TestContext context)
    {
        using LoadedModel loaded = JevSequenceTests.Load(context);
        using BarrierCheckpoint hook = new(JevSessionCheckpoint.BeforeCommit);
        using JevSession session = JevSession.Create(loaded, hook), independent = loaded.CreateJevSession();
        Task<JevResult> run = Task.Run(() => session.Run(Features, "abc"));
        try
        {
            hook.WaitEntered();
            Code(() => session.Run(Features, "abc"), EngineError.SessionBusy);
            Code(session.Reset, EngineError.SessionBusy);
            sbyte[] untouched = Enumerable.Repeat((sbyte)-55, 32).ToArray();
            Code(() => session.CopyState(untouched), EngineError.SessionBusy);
            AssertEx.True(untouched.All(v => v == -55));
            independent.Run(Features, "abc"); independent.Reset(); independent.CopyState(untouched);
        }
        finally { hook.Release.Set(); }
        run.GetAwaiter().GetResult(); session.Reset();
    }

    private static void DisposeWaits(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader(); using LoadedModel loaded = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using BarrierCheckpoint hook = new(JevSessionCheckpoint.BeforeCommit);
        using JevSession session = JevSession.Create(loaded, hook);
        Task<JevResult> run = Task.Run(() => session.Run(Features, "abc"));
        Task? close = null, closeAgain = null;
        try
        {
            hook.WaitEntered(); loaded.Dispose();
            close = Task.Run(session.Dispose);
            // Observe the actual closing predicate, not scheduler timing or a sleep.
            AssertEx.True(SpinWait.SpinUntil(() =>
            {
                try { session.Reset(); return false; }
                catch (EngineException error) { return error.Code == EngineError.Disposed; }
            }, TimeSpan.FromSeconds(10)), "Dispose did not close admission.");
            closeAgain = Task.Run(session.Dispose);
            AssertEx.True(!close.IsCompleted); AssertEx.True(!closeAgain.IsCompleted);
            Code(() => session.Run(Features, "abc"), EngineError.Disposed);
            Code(() => session.CopyState(new sbyte[32]), EngineError.Disposed);
            Code(() => loaded.CreateJevSession(), EngineError.ModelClosing);
            AssertEx.Equal(loaded.ControlledBytes + 2048, loader.Budget.ReservedBytes);
            AssertEx.Equal(1, loader.Budget.ActiveSessions); AssertEx.Equal(0, loaded.MappingDisposeCount);
        }
        finally { hook.Release.Set(); }
        run.GetAwaiter().GetResult(); close!.GetAwaiter().GetResult(); closeAgain!.GetAwaiter().GetResult();
        AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions); AssertEx.Equal(1, loaded.MappingDisposeCount);
        session.Dispose();
    }

    private static void HookFailure(TestContext context)
    {
        using LoadedModel loaded = JevSequenceTests.Load(context);
        ActionCheckpoint hook = new(checkpoint =>
        {
            if (checkpoint == JevSessionCheckpoint.BeforeCommit) throw new InvalidOperationException("test checkpoint");
        });
        using JevSession session = JevSession.Create(loaded, hook);
        AssertEx.Throws<InvalidOperationException>(() => session.Run(Features, "abc"));
        JevSequenceTests.Same(new sbyte[32], JevSequenceTests.State(session));
        hook.Action = null; session.Run(Features, "abc"); session.Reset();
    }

    private static void Reentrant(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader(); using LoadedModel loaded = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        ActionCheckpoint hook = new(null);
        using JevSession session = JevSession.Create(loaded, hook);
        hook.Action = checkpoint =>
        {
            if (checkpoint != JevSessionCheckpoint.BeforeCommit) return;
            loaded.Dispose(); session.Dispose(); session.Dispose();
            AssertEx.Equal(loaded.ControlledBytes + 2048, loader.Budget.ReservedBytes);
            AssertEx.Equal(1, loader.Budget.ActiveSessions); AssertEx.Equal(0, loaded.MappingDisposeCount);
            Code(session.Reset, EngineError.Disposed);
        };
        session.Run(Features, "abc");
        AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions); AssertEx.Equal(1, loaded.MappingDisposeCount);
    }

    private static void ClosedModel(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader(); using LoadedModel loaded = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using JevSession session = loaded.CreateJevSession(); loaded.Dispose(); loaded.Dispose();
        JevResult retained = session.Run(Features, "abc"); sbyte[] retainedState = retained.NextState.ToArray();
        session.Reset(); session.CopyState(new sbyte[32]);
        Code(() => loaded.CreateJevSession(), EngineError.ModelClosing);
        session.Dispose(); session.Dispose();
        JevSequenceTests.Same(retainedState, retained.NextState);
        Code(() => session.Run(Features, "abc"), EngineError.Disposed);
        Code(() => session.Run(Features, "abc"u8), EngineError.Disposed);
        Code(session.Reset, EngineError.Disposed); Code(() => session.CopyState(new sbyte[32]), EngineError.Disposed);
        AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions);
    }

    private static void Budget(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader(new EngineOptions { MaxSessions = 1 });
        using LoadedModel loaded = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using (JevSession session = loaded.CreateJevSession())
        {
            Code(() => loaded.CreateJevSession(), EngineError.BudgetExceeded);
            AssertEx.Equal(1, loader.Budget.ActiveSessions); AssertEx.Equal(loaded.ControlledBytes + 2048, loader.Budget.ReservedBytes);
        }
        using (var blocker = loader.Budget.Reserve(loader.Budget.CapacityBytes - loaded.ControlledBytes - 2047))
        {
            long before = loader.Budget.ReservedBytes;
            Code(() => loaded.CreateJevSession(), EngineError.BudgetExceeded);
            AssertEx.Equal(0, loader.Budget.ActiveSessions); AssertEx.Equal(before, loader.Budget.ReservedBytes);
        }
        using JevSession retry = loaded.CreateJevSession(); retry.Run(Features, "abc");
    }

    private static void ConstructionFailure(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader(); using LoadedModel loaded = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        int failures = 0;
        ActionCheckpoint hook = new(checkpoint =>
        {
            if (checkpoint != JevSessionCheckpoint.Constructing) return;
            AssertEx.Equal(loaded.ControlledBytes + 2048, loader.Budget.ReservedBytes);
            AssertEx.Equal(1, loader.Budget.ActiveSessions);
            failures++;
            throw new InvalidOperationException("deterministic constructor failure after lease reservation");
        });
        AssertEx.Throws<InvalidOperationException>(() => JevSession.Create(loaded, hook));
        AssertEx.Equal(1, failures);
        AssertEx.Equal(loaded.ControlledBytes, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions);
        AssertEx.Equal(0, loaded.MappingDisposeCount);
        using (JevSession retry = loaded.CreateJevSession())
        {
            retry.Run(Features, "abc");
            AssertEx.Equal(loaded.ControlledBytes + 2048, loader.Budget.ReservedBytes); AssertEx.Equal(1, loader.Budget.ActiveSessions);
        }
        AssertEx.Equal(loaded.ControlledBytes, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions);
        loaded.Dispose(); AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions);
        AssertEx.Equal(1, loaded.MappingDisposeCount);
    }

    private static void AdmissionRace(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        for (int i = 0; i < 32; i++)
        {
            using LoadedModel loaded = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
            using Barrier barrier = new(3);
            Task<JevSession?> create = Task.Run(() =>
            {
                barrier.SignalAndWait();
                try { return loaded.CreateJevSession(); }
                catch (EngineException error) when (error.Code == EngineError.ModelClosing) { return null; }
            });
            Task close = Task.Run(() => { barrier.SignalAndWait(); loaded.Dispose(); });
            barrier.SignalAndWait();
            using JevSession? session = create.GetAwaiter().GetResult(); close.GetAwaiter().GetResult();
            if (session is not null) { session.Run(Features, "abc"); session.Dispose(); }
            AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions); AssertEx.Equal(1, loaded.MappingDisposeCount);
        }
    }

    private static void Repeated(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        for (int i = 0; i < 100; i++)
        {
            using LoadedModel loaded = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
            using JevSession session = loaded.CreateJevSession(); session.Run(Features, "abc");
            loaded.Dispose(); session.Run(Features, "def"); session.Dispose();
            AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions); AssertEx.Equal(1, loaded.MappingDisposeCount);
        }
    }

    private static void Code(Action action, EngineError code) => AssertEx.ThrowsWithCode<EngineException, EngineError>(action, e => e.Code, code);

    private static void SessionBudget(ModelLoader loader, LoadedModel loaded, int sessions)
    {
        AssertEx.Equal(loaded.ControlledBytes + 2048L * sessions, loader.Budget.ReservedBytes);
        AssertEx.Equal(sessions, loader.Budget.ActiveSessions);
        AssertEx.Equal(0, loaded.MappingDisposeCount);
    }

    private static void ClosedBudget(ModelLoader loader, LoadedModel loaded, JevSession session)
    {
        session.Dispose(); SessionBudget(loader, loaded, 0);
        loaded.Dispose(); AssertEx.Equal(0L, loader.Budget.ReservedBytes); AssertEx.Equal(0, loader.Budget.ActiveSessions);
        AssertEx.Equal(1, loaded.MappingDisposeCount);
    }

    // The synchronization implementation lives only in the test assembly, never in Runtime.
    private sealed class BarrierCheckpoint(JevSessionCheckpoint target) : IJevSessionCheckpoint, IDisposable
    {
        internal bool Enabled = true;
        internal ManualResetEventSlim Entered { get; } = new();
        internal ManualResetEventSlim Release { get; } = new();
        public void Visit(JevSessionCheckpoint checkpoint)
        {
            if (!Enabled || checkpoint != target) return;
            Entered.Set();
            if (!Release.Wait(TimeSpan.FromSeconds(10))) throw new TestFailureException("Checkpoint release timed out.");
        }
        internal void WaitEntered() => AssertEx.True(Entered.Wait(TimeSpan.FromSeconds(10)), "Checkpoint entry timed out.");
        public void Dispose() { Release.Set(); Entered.Dispose(); Release.Dispose(); }
    }
    private sealed class ActionCheckpoint(Action<JevSessionCheckpoint>? action) : IJevSessionCheckpoint
    {
        internal Action<JevSessionCheckpoint>? Action = action;
        public void Visit(JevSessionCheckpoint checkpoint) => Action?.Invoke(checkpoint);
    }
}
