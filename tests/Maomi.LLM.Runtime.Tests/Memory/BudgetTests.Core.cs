using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Tests.Memory;

internal static partial class BudgetTests
{
    internal static IReadOnlyList<TestCase> Core { get; } = [new("budget-boundaries-and-idempotent-release", Boundaries), new("budget-concurrent-atomic-reservations", Concurrent),
        new("scratch-zero-on-return-and-resize", Scratch)];

    private static void Scratch(TestContext _)
    {
        var budget = new MemoryBudget(4096, 1);
        using (var arena = new InferenceScratch())
        {
            foreach (int size in new[] { 512, 3, 0, 512, 1024, 7, 999 })
            {
                using var allowance = budget.Reserve(arena.Claim(size));
                for (int step = 0; step < 2; step++)
                {
                    byte[] storage = arena.Rent(size, allowance);
                    try
                    {
                        AssertEx.True(!storage.AsSpan().ContainsAnyExcept((byte)0));
                        storage.AsSpan(0, size).Fill(123);
                        AssertEx.Throws<InvalidOperationException>(() => arena.Rent(size, allowance));
                    }
                    finally { arena.Return(); }
                    AssertEx.True(!storage.AsSpan().ContainsAnyExcept((byte)0));
                }
                arena.Release();
            }

            using var retained = budget.Reserve(arena.Claim(8));
            byte[] first = arena.Rent(8, retained);
            first.AsSpan(0, 8).Fill(37);
            arena.Return(false);
            byte[] second = arena.Rent(8, retained);
            AssertEx.True(second.AsSpan(0, 8).ToArray().All(value => value == 37));
            arena.Return(false);
            arena.Release();
            AssertEx.True(second.AsSpan(0, 8).IndexOfAnyExcept((byte)0) < 0);
            AssertEx.Throws<InvalidOperationException>(() => arena.Return());
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
    }

    private static void Boundaries(TestContext context)
    {
        AssertEx.Throws<ArgumentOutOfRangeException>(() => new MemoryBudget(-1, 1));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => new MemoryBudget(1, -1));
        MemoryBudget zero = new(0, 0);
        using (zero.Reserve(0)) AssertEx.Equal(0L, zero.ReservedBytes);
        Error(() => zero.Reserve(1)); Error(() => zero.ReserveSession(0));
        MemoryBudget budget = new(long.MaxValue, 1);
        AssertEx.Throws<ArgumentOutOfRangeException>(() => budget.Reserve(-1));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => budget.ReserveSession(-1));
        MemoryReservation full = budget.Reserve(long.MaxValue);
        Error(() => budget.Reserve(1));
        AssertEx.Equal(long.MaxValue, budget.ReservedBytes);
        AssertEx.Equal(long.MaxValue, budget.HighWaterBytes);
        full.Dispose(); full.Dispose(); AssertEx.Equal(0L, budget.ReservedBytes);
        using (MemoryReservation session = budget.ReserveSession(123))
        {
            AssertEx.Equal(1, budget.ActiveSessions); Error(() => budget.ReserveSession(0));
            AssertEx.Equal(123L, budget.ReservedBytes);
        }
        AssertEx.Equal(0, budget.ActiveSessions); AssertEx.Equal(0L, budget.ReservedBytes);
        MemoryBudget small = new(100, 2);
        using MemoryReservation a = small.Reserve(90);
        Error(() => a.Resize(101)); AssertEx.Equal(90L, a.Bytes); AssertEx.Equal(90L, small.ReservedBytes);
        a.Resize(100); AssertEx.Equal(100L, small.HighWaterBytes);
        a.Resize(10); AssertEx.Equal(10L, small.ReservedBytes);
        a.Dispose(); AssertEx.ThrowsWithCode<EngineException, EngineError>(() => a.Resize(1), e => e.Code, EngineError.Disposed);
        MemoryReservation concurrentRelease = small.ReserveSession(100);
        Parallel.For(0, 32, _ => concurrentRelease.Dispose());
        AssertEx.Equal(0L, small.ReservedBytes); AssertEx.Equal(0, small.ActiveSessions);
        AssertEx.Throws<ArgumentOutOfRangeException>(() => new ModelLoader(new() { GgufReadLimits = new() { MaxMetadataBytes = long.MaxValue } }));
        long parser = new ModelLoader().ParseReservationBytes;
        ModelLoader minusOne = new(new() { MaxControlledBytes = parser - 1 });
        AssertEx.Equal(EngineError.BudgetExceeded, minusOne.Inspect(context.GetFixturePath("jev/maomi-jev-reference.gguf")).Capability.Issues.Single().Code);
        AssertEx.Equal(0L, minusOne.Budget.HighWaterBytes);
    }
    private static void Concurrent(TestContext context)
    {
        MemoryBudget budget = new(64, 4);
        using Barrier barrier = new(17);
        int accepted = 0;
        Task[] tasks = Enumerable.Range(0, 16).Select(_ => Task.Factory.StartNew(() =>
        {
            barrier.SignalAndWait();
            MemoryReservation? reservation = null;
            try { reservation = budget.ReserveSession(16); Interlocked.Increment(ref accepted); }
            catch (EngineException e) when (e.Code == EngineError.BudgetExceeded) { }
            barrier.SignalAndWait();
            barrier.SignalAndWait();
            reservation?.Dispose(); reservation?.Dispose();
        }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
        barrier.SignalAndWait(); barrier.SignalAndWait();
        AssertEx.Equal(4, accepted); AssertEx.Equal(64L, budget.ReservedBytes); AssertEx.Equal(4, budget.ActiveSessions);
        barrier.SignalAndWait(); Task.WaitAll(tasks);
        AssertEx.Equal(0L, budget.ReservedBytes); AssertEx.Equal(0, budget.ActiveSessions); AssertEx.Equal(64L, budget.HighWaterBytes);
    }
    private static void Error(Action action) => AssertEx.ThrowsWithCode<EngineException, EngineError>(action, e => e.Code, EngineError.BudgetExceeded);
}
