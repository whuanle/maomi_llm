using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;
using System.Runtime.InteropServices;
namespace Maomi.LLM.Runtime.Tests.Memory;

internal static class ArenaTests
{
    internal static IReadOnlyList<TestCase> All { get; } = [
        new("aligned-budget-and-release", Budget),
        new("static-lifetime-reuse-preserves-live-values", Reuse),
        new("stable-first-fit-with-multiple-gap-insertions", GapInsertions),
        new("invalid-lifetimes-and-overflow", Invalid)];
    private static unsafe void Budget(TestContext _)
    {
        MemoryBudget budget = new(95, 1);
        using (WorkspaceArena arena = new(budget, 64, 32))
        {
            AssertEx.Equal(95L, budget.ReservedBytes);
            fixed (byte* p = arena.GetSpan(0, 64)) AssertEx.Equal(0UL, (ulong)p % 32);
            AssertEx.Throws<EngineException>(() => new WorkspaceArena(budget, 1));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => arena.GetSpan(63, 2));
            arena.Dispose(); arena.Dispose(); AssertEx.Equal(0L, budget.ReservedBytes);
            AssertEx.Throws<ObjectDisposedException>(() => arena.GetSpan(0, 0));
        }
        using (WorkspaceArena zero = new(budget, 0)) AssertEx.Equal(0L, budget.ReservedBytes);
        AssertEx.Throws<ArgumentOutOfRangeException>(() => new WorkspaceArena(budget, 1, 3));
        AssertEx.Throws<OverflowException>(() => new WorkspaceArena(budget, int.MaxValue, 64));
        AssertEx.Throws<OperationCanceledException>(() => new WorkspaceArena(budget, 1, 64, new CancellationToken(true)));
        AssertEx.Equal(0L, budget.ReservedBytes);
    }
    private static void Reuse(TestContext _)
    {
        ExecutionPlan plan = BufferLifetimePlanner.Plan(["A", "B", "C"], [new("a", 16, 16, 0, 1), new("live", 16, 16, 0, 2), new("c", 16, 16, 2, 2)]);
        AssertEx.Equal(32, plan.PeakWorkspaceBytes);
        AssertEx.Equal(plan.Buffers[0].Offset, plan.Buffers[2].Offset);
        AssertEx.True(plan.Buffers[0].Offset != plan.Buffers[1].Offset);
        MemoryBudget budget = new(128, 1);
        using WorkspaceArena arena = plan.CreateWorkspace(budget);
        bool intact = true;
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int repeat = 0; repeat < 100; repeat++)
        {
            arena.GetSpan(plan.Buffers[0].Offset, 16).Fill(7);
            arena.GetSpan(plan.Buffers[1].Offset, 16).Fill(9);
            arena.GetSpan(plan.Buffers[2].Offset, 16).Fill(3);
            foreach (byte value in arena.GetSpan(plan.Buffers[1].Offset, 16)) intact &= value == 9;
        }
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        AssertEx.True(intact); AssertEx.Equal(0L, allocated);
        AssertEx.Equal(47L, budget.HighWaterBytes);
        AssertEx.Throws<OperationCanceledException>(() => plan.CreateWorkspace(budget, new CancellationToken(true)));
    }
    private static void GapInsertions(TestContext _)
    {
        // B replaces the expired first buffer with two live buffers in input order.
        // C can use the padding between them while both are still live.
        ExecutionPlan plan = BufferLifetimePlanner.Plan(["A", "B", "C"], [
            new("small", 3, 1, 1, 2),
            new("expired", 16, 16, 0, 0),
            new("empty", 0, 32, 1, 1),
            new("aligned", 8, 8, 1, 2),
            new("tail", 16, 16, 0, 2),
            new("padding", 4, 4, 2, 2)]);
        AssertEx.Equal(32, plan.PeakWorkspaceBytes);
        AssertEx.Equal(32, plan.Alignment);
        AssertEx.True(plan.Buffers.Select(buffer => buffer.Offset).SequenceEqual([0, 0, 0, 8, 16, 4]));
    }
    private static void Invalid(TestContext _)
    {
        AssertEx.Throws<ArgumentException>(() => BufferLifetimePlanner.Plan(["A"], [new("x", 1, 1, 0, 1)]));
        AssertEx.Throws<ArgumentException>(() => BufferLifetimePlanner.Plan(["A"], [new("x", 1, 1, 0, 0), new("x", 1, 1, 0, 0)]));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => BufferLifetimePlanner.Plan(["A"], [new("x", 1, 3, 0, 0)]));
        AssertEx.Throws<OverflowException>(() => BufferLifetimePlanner.Plan(["A"], [new("x", int.MaxValue, 1, 0, 0), new("y", 1, 1, 0, 0)]));
        AssertEx.Equal(0, BufferLifetimePlanner.Plan([], []).PeakWorkspaceBytes);
        AssertEx.Equal(0, BufferLifetimePlanner.Plan(["A"], [new("z", 0, 64, 0, 0)]).PeakWorkspaceBytes);
    }
}


