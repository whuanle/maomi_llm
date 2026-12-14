using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Tests.Execution;

internal static partial class CpuSchedulerTests
{
    internal static IReadOnlyList<TestCase> All => [.. Core, new("loaders-models-share-budget-and-scheduler", Shared),
        new("spare-permit-never-queues-or-leaks", Spare)];

    private static void Spare(TestContext context)
    {
        using var scheduler = new CpuScheduler(2, 0);
        scheduler.Execute(_ =>
        {
            AssertEx.True(!scheduler.TryExecuteSpare(() => throw new Exception("nested")));
            Join(Start(() => AssertEx.True(scheduler.TryExecuteSpare(() =>
            {
                AssertEx.Equal(2, scheduler.ActiveCompute);
                Join(Start(() => AssertEx.True(!scheduler.TryExecuteSpare(() => throw new Exception("full")))));
            }))));
        });
        AssertEx.Throws<InvalidOperationException>(() => scheduler.TryExecuteSpare(() => throw new InvalidOperationException()));
        AssertEx.Equal(0, scheduler.ActiveCompute);
        AssertEx.Equal(0, scheduler.QueuedOperations);
        scheduler.Dispose();
        AssertEx.True(!scheduler.TryExecuteSpare(() => throw new Exception("closed")));
    }

    private static void Shared(TestContext context)
    {
        EngineOptions options = new() { MaxCpuConcurrency = 2 }; MemoryBudget budget = new(options.MaxControlledBytes, options.MaxSessions, 2);
        ModelLoader a = ModuleComposition.CreateLoader(options, budget), b = ModuleComposition.CreateLoader(options, budget); AssertEx.True(ReferenceEquals(a.CpuScheduler, b.CpuScheduler));
        using LoadedModel first = a.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf")), second = b.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        AssertEx.True(ReferenceEquals(first.CpuScheduler, second.CpuScheduler));
        AssertEx.Throws<ArgumentException>(() => ModuleComposition.CreateLoader(new() { MaxCpuConcurrency = 1 }, budget));
        using var session = first.CreateJevSession(); using ManualResetEventSlim release = new(); using CountdownEvent entered = new(2);
        Task[] owners = Enumerable.Range(0, 2).Select(_ => Start(() => budget.CpuScheduler.Execute(_ => { entered.Signal(); release.Wait(); }))).ToArray(); Task? request = null;
        try { AssertEx.True(entered.Wait(TimeSpan.FromSeconds(10))); request = Start(() => session.Run(new sbyte[16], "abc")); Wait(() => budget.CpuScheduler.QueuedOperations == 1); AssertEx.True(!request.IsCompleted); }
        finally { release.Set(); foreach (Task owner in owners) Join(owner); if (request is not null) Join(request); }
        AssertEx.Equal(2, budget.CpuScheduler.HighWaterCompute); budget.CpuScheduler.Dispose();
    }
}
