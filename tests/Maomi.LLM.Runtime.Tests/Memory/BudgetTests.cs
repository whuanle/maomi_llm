using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Tests.Memory;

internal static partial class BudgetTests
{
    internal static IReadOnlyList<TestCase> All => [.. Core, new("budget-shared-loader-and-session-limits", Shared), new("budget-shared-loaders-compete-at-real-load", CompetingLoaders), new("budget-session-workspace-failure-rolls-back-slot", Workspace)];

    private static void Shared(TestContext context)
    {
        EngineOptions options = new() { MaxSessions = 1 };
        MemoryBudget budget = new(options.MaxControlledBytes, options.MaxSessions);
        ModelLoader first = ModuleComposition.CreateLoader(options, budget), second = ModuleComposition.CreateLoader(options, budget);
        AssertEx.True(ReferenceEquals(budget, first.Budget) && ReferenceEquals(first.Budget, second.Budget));
        AssertEx.Throws<ArgumentException>(() => ModuleComposition.CreateLoader(options with { MaxSessions = 2 }, budget));
        AssertEx.Throws<ArgumentException>(() => ModuleComposition.CreateLoader(options with { MaxControlledBytes = 1 }, budget));
        using LoadedModel a = first.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using LoadedModel b = second.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        using (ModelLease lease = a.AcquireSessionLease(JevRuntime.Instance))
        {
            Error(() => b.AcquireSessionLease(JevRuntime.Instance)); AssertEx.Equal(1, budget.ActiveSessions);
        }
        using (b.AcquireSessionLease(JevRuntime.Instance)) AssertEx.Equal(1, budget.ActiveSessions);
        long before = budget.ReservedBytes;
        using (budget.Reserve(budget.CapacityBytes - before))
        {
            Error(() => first.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf")));
            AssertEx.Equal(EngineError.BudgetExceeded, second.Inspect(context.GetFixturePath("jev/maomi-jev-reference.gguf")).Capability.Issues.Single().Code);
        }
        AssertEx.Equal(before, budget.ReservedBytes);
    }

    private static void CompetingLoaders(TestContext context)
    {
        long parseBytes = ModuleComposition.CreateLoader().ParseReservationBytes + JevRuntime.Adapter.ValidationAllowanceBytes;
        EngineOptions options = new() { MaxControlledBytes = parseBytes };
        MemoryBudget budget = new(parseBytes, options.MaxSessions);
        using ManualResetEventSlim atMapping = new(), proceed = new();
        ModelLoader first = ModuleComposition.CreateLoader(options, budget, stream =>
        {
            atMapping.Set(); proceed.Wait(); return new WeightMapping(stream);
        });
        ModelLoader second = ModuleComposition.CreateLoader(options, budget);
        string path = context.GetFixturePath("jev/maomi-jev-reference.gguf");
        Task<LoadedModel> pending = Task.Run(() => first.Load(path));
        try
        {
            AssertEx.True(atMapping.Wait(TimeSpan.FromSeconds(10)), "First loader did not reach mapping.");
            Error(() => second.Load(path));
            AssertEx.True(budget.ReservedBytes > 0 && budget.ReservedBytes < parseBytes);
        }
        finally { proceed.Set(); }
        using (LoadedModel loaded = pending.GetAwaiter().GetResult())
            AssertEx.Equal(loaded.ControlledBytes, budget.ReservedBytes);
        AssertEx.Equal(0L, budget.ReservedBytes);
        using (second.Load(path)) AssertEx.Equal(parseBytes, budget.HighWaterBytes);
        AssertEx.Equal(0L, budget.ReservedBytes);
    }

    private static void Workspace(TestContext context)
    {
        ModelLoader loader = ModuleComposition.CreateLoader();
        using LoadedModel model = loader.Load(context.GetFixturePath("jev/maomi-jev-reference.gguf"));
        long resident = loader.Budget.ReservedBytes;
        using (loader.Budget.Reserve(loader.Budget.CapacityBytes - resident - 2047))
        {
            Error(() => model.AcquireSessionLease(JevRuntime.Instance)); AssertEx.Equal(0, loader.Budget.ActiveSessions);
        }
        AssertEx.Equal(resident, loader.Budget.ReservedBytes);
        using (model.AcquireSessionLease(JevRuntime.Instance)) AssertEx.Equal(resident + 2048, loader.Budget.ReservedBytes);
        AssertEx.Equal(resident, loader.Budget.ReservedBytes);
    }
}
