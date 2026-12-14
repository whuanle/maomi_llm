using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.State;
using Maomi.LLM.Runtime.Tests;

internal static partial class KvCacheTests
{
    private static void RetainedBlocks(TestContext context)
    {
        var budget = new MemoryBudget(64 * 1024, 1);
        using var scheduler = budget.CpuScheduler;
        using (var cache = new KvCache(budget, new(2, 1, 2, 5, KvCacheElementType.Float32, blockTokens: 2)))
        {
            long empty = budget.ReservedBytes;
            cache.Reset(int.MaxValue);
            AssertEx.Equal(empty, budget.ReservedBytes);
            Fill(5);
            long full = budget.ReservedBytes;
            cache.Reset(int.MaxValue);
            AssertEx.Equal(full, cache.ControlledBytes);
            CheckEmpty(5);
            Fill(5);
            cache.Reset(1);
            long one = budget.ReservedBytes;
            AssertEx.True(empty < one && one < full);
            AssertEx.Equal(one, cache.ControlledBytes);
            CheckEmpty(2);
            using (var tx = cache.BeginTransaction(cache.Revision))
            {
                AssertEx.Throws<InvalidOperationException>(() => cache.Reset(1));
                AssertEx.Throws<ArgumentOutOfRangeException>(() => tx.ReadKeys(0, 0, new byte[8]));
                AssertEx.Throws<InvalidOperationException>(() => tx.AdvanceTo(1));
                long before = GC.GetAllocatedBytesForCurrentThread();
                tx.EnsureCapacity(2);
                AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
                tx.WriteTokenIds(0, [8, 9]);
                tx.EnsureCapacity(5);
            }
            AssertEx.Equal(empty, budget.ReservedBytes);
            Fill(5);
            cache.Reset();
            AssertEx.Equal(empty, budget.ReservedBytes);
            Fill(5);
            cache.Reset(2);

            void Fill(int count)
            {
                using var tx = cache.BeginTransaction(cache.Revision);
                tx.WriteTokenIds(0, Enumerable.Repeat(37, count).ToArray());
                byte[] data = Enumerable.Repeat((byte)73, count * 8).ToArray();
                for (int layer = 0; layer < 2; layer++)
                {
                    tx.WriteKeys(layer, 0, data);
                    tx.WriteValues(layer, 0, data);
                }
                tx.AdvanceTo(count);
                tx.Commit();
            }

            void CheckEmpty(int capacity)
            {
                AssertEx.Equal(0, cache.CommittedTokenCount);
                AssertEx.Throws<ArgumentOutOfRangeException>(() => cache.ReadTokenIds(0, new int[1]));
                // Inspect physical storage separately from the public logical bounds.
                var ids = new int[capacity];
                cache.CopyIds(0, ids);
                AssertEx.True(ids.All(x => x == 0));
                byte[] bytes = new byte[capacity * 8];
                for (int layer = 0; layer < 2; layer++)
                foreach (bool keys in new[] { false, true })
                {
                    Array.Fill(bytes, (byte)1);
                    cache.ReadBytes(keys, layer, 0, bytes);
                    AssertEx.True(bytes.All(x => x == 0));
                }
            }
        }
        AssertEx.Equal(0L, budget.ReservedBytes);
    }
}
