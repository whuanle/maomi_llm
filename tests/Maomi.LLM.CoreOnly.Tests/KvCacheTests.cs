using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.State;
using Maomi.LLM.Runtime.Tests;

internal static partial class KvCacheTests
{
    internal static IReadOnlyList<TestCase> All =>
    [
        new("kv-layout-accounting-and-overflow", Layout),
        new("kv-multiblock-layer-and-offset-copies", MultiBlock),
        new("kv-coverage-and-partial-commit", Coverage),
        new("kv-rollback-existing-partial-block", Rollback),
        new("kv-bounds-and-append-only", Bounds),
        new("kv-revision-reset-and-duplicate-writer", Revisions),
        new("kv-budget-growth-is-atomic", Budget),
        new("kv-owner-disposal-defers-release", Closing),
        new("kv-concurrent-writer-admission", Concurrent),
        new("kv-each-layer-and-id-coverage-required", EveryCoverage),
        new("kv-owner-isolation-and-overflow-rollback", Isolation),
        new("kv-large-block-rollback-and-layer-isolation", LargeBlocks),
        new("kv-bounded-reuse-zeroing-rollback-and-release", RetainedBlocks),
    ];

    private static KvCacheLayout Small() => new(2, 1, 2, 20, KvCacheElementType.Float16, 3);
    private static MemoryBudget NewBudget(long capacity = 1_000_000) => new(capacity, 1);
    private static void Fill(KvCacheTransaction tx, int offset, int count, byte seed = 7)
    {
        byte[] bytes = Enumerable.Repeat(seed, count * 4).ToArray();
        for (int layer = 0; layer < 2; layer++) { tx.WriteKeys(layer, offset, bytes); tx.WriteValues(layer, offset, bytes); }
        tx.WriteTokenIds(offset, Enumerable.Range(offset + 10, count).ToArray());
    }
    private static void Layout(TestContext _)
    {
        foreach (KvCacheElementType type in Enum.GetValues<KvCacheElementType>())
        {
            KvCacheLayout layout = new(32, 8, 128, 4096, type);
            AssertEx.Equal(type == KvCacheElementType.Float32 ? 4 : 2, layout.ElementSizeBytes);
            AssertEx.Equal(32L * 8 * 128 * 2 * layout.ElementSizeBytes, layout.BytesPerToken);
            AssertEx.Equal(16, layout.BlockTokens);
        }
        AssertEx.Throws<ArgumentOutOfRangeException>(() => new KvCacheLayout(0, 1, 1, 1, KvCacheElementType.Float32));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => new KvCacheLayout(1, 1, 1, 1, (KvCacheElementType)99));
        AssertEx.Throws<OverflowException>(() => new KvCacheLayout(int.MaxValue, int.MaxValue, int.MaxValue, 1, KvCacheElementType.Float32));
    }
    private static void LargeBlocks(TestContext _)
    {
        const int stride = 512 * sizeof(float);
        var budget = NewBudget(900_000);
        using var scheduler = budget.CpuScheduler;
        using (var cache = new KvCache(budget, new(6, 8, 64, 33, KvCacheElementType.Float32)))
        {
            long empty = budget.ReservedBytes;
            byte[] bytes = new byte[33 * stride];
            using (var tx = cache.BeginTransaction(0))
            {
                tx.WriteTokenIds(0, new int[33]);
                for (int layer = 0; layer < 6; layer++)
                {
                    Array.Fill(bytes, (byte)(layer + 1));
                    tx.WriteKeys(layer, 0, bytes);
                    Array.Fill(bytes, (byte)(layer + 11));
                    tx.WriteValues(layer, 0, bytes);
                }
                tx.AdvanceTo(17);
                tx.Commit();
            }
            using (var tx = cache.BeginTransaction(1))
            {
                var two = new byte[2 * stride];
                for (int layer = 0; layer < 6; layer++)
                {
                    tx.ReadKeys(layer, 15, two);
                    AssertEx.True(two.All(x => x == layer + 1));
                    tx.ReadValues(layer, 15, two);
                    AssertEx.True(two.All(x => x == layer + 11));
                }
                tx.WriteValues(5, 17, bytes.AsSpan(0, 16 * stride));
            }
            var suffix = new byte[15 * stride];
            cache.ReadBytes(false, 5, 17, suffix);
            AssertEx.True(suffix.All(x => x == 0));
            cache.Reset(1);
            cache.ReadBytes(true, 0, 0, suffix);
            AssertEx.True(suffix.All(x => x == 0));
            cache.Reset();
            AssertEx.Equal(empty, budget.ReservedBytes);
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
    }

    private static void MultiBlock(TestContext _)
    {
        MemoryBudget budget = NewBudget();
        using (KvCache cache = new(budget, Small()))
        {
            using (KvCacheTransaction tx = cache.BeginTransaction(0))
            {
                Fill(tx, 0, 8);
                tx.WriteValues(1, 0, Enumerable.Range(0, 32).Select(x => (byte)x).ToArray());
                tx.AdvanceTo(8); tx.Commit();
            }
            AssertEx.Equal(8, cache.CommittedTokenCount); AssertEx.Equal(1L, cache.Revision);
            int[] ids = new int[4]; cache.ReadTokenIds(3, ids); AssertEx.True(ids.SequenceEqual([13, 14, 15, 16]));
            using KvCacheTransaction read = cache.BeginTransaction(1);
            byte[] values = new byte[20]; read.ReadValues(1, 2, values);
            AssertEx.True(values.SequenceEqual(Enumerable.Range(8, 20).Select(x => (byte)x)));
            read.ReadKeys(1, 2, values); AssertEx.True(values.All(x => x == 7));
            AssertEx.Equal(cache.ControlledBytes, budget.ReservedBytes);
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
    }
    private static void Coverage(TestContext _)
    {
        MemoryBudget budget = NewBudget();
        using (KvCache cache = new(budget, Small()))
        {
            using KvCacheTransaction tx = cache.BeginTransaction(0);
            tx.EnsureCapacity(12); tx.WriteKeys(0, 0, new byte[20]);
            AssertEx.Throws<InvalidOperationException>(() => tx.AdvanceTo(1));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => tx.ReadValues(0, 0, new byte[4]));
            tx.ReadKeys(0, 4, new byte[4]);
            Fill(tx, 0, 2); tx.AdvanceTo(2); Fill(tx, 2, 3, 9);
            AssertEx.Equal(2, tx.ValidTokenCount); tx.Commit();
            AssertEx.Equal(2, cache.CommittedTokenCount);
            using KvCacheTransaction next = cache.BeginTransaction(1);
            AssertEx.Throws<ArgumentOutOfRangeException>(() => next.ReadKeys(0, 2, new byte[4]));
            AssertEx.Throws<InvalidOperationException>(() => next.AdvanceTo(3));
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
    }
    private static void Rollback(TestContext _)
    {
        MemoryBudget budget = NewBudget();
        using (KvCache cache = new(budget, Small()))
        {
            using (KvCacheTransaction tx = cache.BeginTransaction(0)) { Fill(tx, 0, 2); tx.AdvanceTo(2); tx.Commit(); }
            long resident = cache.ControlledBytes;
            using (KvCacheTransaction tx = cache.BeginTransaction(1)) { Fill(tx, 2, 7, 99); tx.AdvanceTo(9); }
            AssertEx.Equal(resident, cache.ControlledBytes); AssertEx.Equal(2, cache.CommittedTokenCount); AssertEx.Equal(1L, cache.Revision);
            using KvCacheTransaction next = cache.BeginTransaction(1);
            AssertEx.Throws<ArgumentOutOfRangeException>(() => next.ReadKeys(0, 2, new byte[4]));
            Fill(next, 2, 1, 3); next.AdvanceTo(3); byte[] bytes = new byte[12]; next.ReadKeys(0, 0, bytes);
            AssertEx.True(bytes.Take(8).All(x => x == 7) && bytes.Skip(8).All(x => x == 3)); next.Commit();
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
    }
    private static void Bounds(TestContext _)
    {
        MemoryBudget budget = NewBudget();
        using (KvCache cache = new(budget, Small()))
        {
            using (KvCacheTransaction tx = cache.BeginTransaction(0))
            {
                AssertEx.Throws<ArgumentOutOfRangeException>(() => tx.EnsureCapacity(21));
                AssertEx.Throws<ArgumentOutOfRangeException>(() => tx.WriteKeys(2, 0, new byte[4]));
                AssertEx.Throws<ArgumentOutOfRangeException>(() => tx.WriteValues(-1, 0, new byte[4]));
                AssertEx.Throws<ArgumentException>(() => tx.WriteKeys(0, 0, new byte[3]));
                AssertEx.Throws<ArgumentException>(() => tx.ReadValues(0, 0, new byte[3]));
                AssertEx.Throws<ArgumentOutOfRangeException>(() => tx.WriteKeys(0, -1, new byte[4]));
                AssertEx.Throws<ArgumentOutOfRangeException>(() => tx.WriteKeys(0, 1, new byte[4]));
                AssertEx.Throws<ArgumentOutOfRangeException>(() => tx.WriteTokenIds(1, [1]));
                AssertEx.Throws<ArgumentOutOfRangeException>(() => tx.ReadKeys(0, int.MaxValue, new byte[4]));
                Fill(tx, 0, 2); tx.AdvanceTo(2); tx.Commit();
                AssertEx.Throws<ObjectDisposedException>(() => tx.Commit());
            }
            using KvCacheTransaction append = cache.BeginTransaction(1);
            AssertEx.Throws<ArgumentOutOfRangeException>(() => append.WriteKeys(0, 1, new byte[4]));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => append.WriteTokenIds(1, [1]));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => cache.ReadTokenIds(-1, new int[1]));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => cache.ReadTokenIds(2, new int[1]));
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
    }
    private static void Revisions(TestContext _)
    {
        MemoryBudget budget = NewBudget();
        using (KvCache cache = new(budget, Small()))
        {
            using (KvCacheTransaction tx = cache.BeginTransaction(0))
            {
                AssertEx.Throws<InvalidOperationException>(() => cache.BeginTransaction(0));
                AssertEx.Throws<InvalidOperationException>(() => cache.Reset()); tx.Commit();
            }
            AssertEx.True(AssertEx.Throws<InvalidOperationException>(() => cache.BeginTransaction(0)).Message.Contains("revision", StringComparison.OrdinalIgnoreCase));
            cache.Reset(); AssertEx.Equal(2L, cache.Revision); AssertEx.Equal(0, cache.CommittedTokenCount);
            AssertEx.Throws<InvalidOperationException>(() => cache.BeginTransaction(1));
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
    }
    private static void Budget(TestContext _)
    {
        MemoryBudget budget = NewBudget();
        using (KvCache cache = new(budget, Small()))
        {
            using KvCacheTransaction tx = cache.BeginTransaction(0);
            Fill(tx, 0, 2); long before = budget.ReservedBytes;
            using (budget.Reserve(budget.CapacityBytes - before - 1200))
            {
                long held = budget.ReservedBytes;
                AssertEx.Throws<EngineException>(() => tx.EnsureCapacity(20)); AssertEx.Equal(held, budget.ReservedBytes);
            }
            AssertEx.Equal(before, budget.ReservedBytes); tx.AdvanceTo(2); tx.Commit();
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
        MemoryBudget tiny = NewBudget(1); AssertEx.Throws<EngineException>(() => new KvCache(tiny, Small())); AssertEx.Equal(0L, tiny.ReservedBytes);
    }
    private static void Closing(TestContext _)
    {
        MemoryBudget budget = NewBudget(); KvCache cache = new(budget, Small()); KvCacheTransaction tx = cache.BeginTransaction(0);
        Fill(tx, 0, 4); tx.AdvanceTo(4); cache.Dispose();
        AssertEx.True(budget.ReservedBytes > 0); AssertEx.Throws<ObjectDisposedException>(() => cache.BeginTransaction(0));
        AssertEx.Throws<ObjectDisposedException>(() => tx.Commit()); AssertEx.Equal(0L, budget.ReservedBytes);
        tx.Dispose(); cache.Dispose(); AssertEx.Equal(0L, budget.ReservedBytes);
        cache = new(budget, Small()); tx = cache.BeginTransaction(0); cache.Dispose(); tx.Dispose(); AssertEx.Equal(0L, budget.ReservedBytes);
    }
    private static void Concurrent(TestContext _)
    {
        MemoryBudget budget = NewBudget();
        using (KvCache cache = new(budget, Small()))
        {
            using Barrier barrier = new(3); KvCacheTransaction? winner = null; int admitted = 0, rejected = 0;
            Task[] tasks = Enumerable.Range(0, 2).Select(i => Task.Run(() =>
            {
                barrier.SignalAndWait();
                try { KvCacheTransaction tx = cache.BeginTransaction(0); Interlocked.Increment(ref admitted); Interlocked.Exchange(ref winner, tx); }
                catch (InvalidOperationException) { Interlocked.Increment(ref rejected); }
            })).ToArray();
            barrier.SignalAndWait(); Task.WaitAll(tasks); AssertEx.Equal(1, admitted); AssertEx.Equal(1, rejected); winner!.Dispose();
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
    }
    private static void EveryCoverage(TestContext _)
    {
        MemoryBudget budget = NewBudget();
        using (KvCache cache = new(budget, Small()))
        {
            using KvCacheTransaction tx = cache.BeginTransaction(0);
            tx.WriteTokenIds(0, [3]);
            for (int layer = 0; layer < 2; layer++)
            {
                AssertEx.Throws<InvalidOperationException>(() => tx.AdvanceTo(1));
                tx.WriteKeys(layer, 0, new byte[4]);
                AssertEx.Throws<InvalidOperationException>(() => tx.AdvanceTo(1));
                tx.WriteValues(layer, 0, new byte[4]);
            }
            tx.AdvanceTo(1);
            AssertEx.Throws<ArgumentOutOfRangeException>(() => tx.AdvanceTo(0));
            tx.Commit();
            using KvCacheTransaction next = cache.BeginTransaction(1);
            for (int layer = 0; layer < 2; layer++) { next.WriteKeys(layer, 1, new byte[4]); next.WriteValues(layer, 1, new byte[4]); }
            AssertEx.Throws<InvalidOperationException>(() => next.AdvanceTo(2));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => next.ReadTokenIds(1, new int[1]));
            next.WriteTokenIds(1, [4]); next.AdvanceTo(2); next.Commit();
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
    }
    private static void Isolation(TestContext _)
    {
        MemoryBudget budget = NewBudget();
        using (KvCache first = new(budget, Small()))
        using (KvCache second = new(budget, Small()))
        {
            using KvCacheTransaction a = first.BeginTransaction(0), b = second.BeginTransaction(0);
            Fill(a, 0, 1, 9); a.AdvanceTo(1); a.Commit();
            AssertEx.Throws<ArgumentOutOfRangeException>(() => b.ReadKeys(0, 0, new byte[4]));
            Fill(b, 0, 1, 4); byte[] bytes = new byte[4]; b.ReadKeys(0, 0, bytes); AssertEx.True(bytes.All(x => x == 4));
            using KvCacheTransaction reader = first.BeginTransaction(1); reader.ReadKeys(0, 0, bytes); AssertEx.True(bytes.All(x => x == 9));
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
        using (KvCache huge = new(budget, new KvCacheLayout(1, 1, int.MaxValue, 10, KvCacheElementType.Float32)))
        {
            using KvCacheTransaction tx = huge.BeginTransaction(0); long before = budget.ReservedBytes;
            AssertEx.Throws<OverflowException>(() => tx.EnsureCapacity(1)); AssertEx.Equal(before, budget.ReservedBytes);
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
        MemoryBudget limited = NewBudget(256);
        using (KvCache cache = new(limited, Small()))
        {
            long before = limited.ReservedBytes;
            AssertEx.Throws<EngineException>(() => cache.BeginTransaction(0)); AssertEx.Equal(before, limited.ReservedBytes);
        }
        AssertEx.Equal(0L, limited.ReservedBytes);
    }
}
