using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Models;
using Maomi.LLM.Runtime.Models.Translation.Marian;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class MarianParallelTests
{
    internal static void Run(TestContext context)
    {
        using var scheduler = new CpuScheduler(2, 0);
        foreach (var cpu in new[] { CpuKernelDispatch.Prepare(), CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }) })
        {
            if (cpu.Mode != CpuKernelMode.Avx2) return;
            var projection = new MarianParallelProjection(scheduler, 2, cpu);
            var random = new Random(20261223);
            foreach (var encoding in new[] { WeightEncoding.F32, WeightEncoding.F16, WeightEncoding.Q8_0 })
            {
                const int width = 512, columns = 2051;
                int rows = encoding == WeightEncoding.F32 ? 3 : 1;
                int bytes = encoding switch { WeightEncoding.F32 => 2048, WeightEncoding.F16 => 1024, _ => 544 };
                var weights = new byte[columns * bytes];
                random.NextBytes(weights);
                if (encoding == WeightEncoding.F32)
                {
                    foreach (ref float f in MemoryMarshal.Cast<byte, float>(weights)) f = random.NextSingle() - .5f;
                }
                else
                {
                    int step = encoding == WeightEncoding.F16 ? 2 : 34;
                    for (int i = 0; i < weights.Length; i += step)
                        BitConverter.TryWriteBytes(weights.AsSpan(i), (Half)(random.NextSingle() - .5f));
                }
                var input = Enumerable.Range(0, rows * width).Select(_ => random.NextSingle() - .5f).ToArray();
                var expected = new float[rows * columns];
                var output = Enumerable.Repeat(float.NaN, expected.Length + 2).ToArray();
                AssertEx.True(MappedLinear.TryEncoded(cpu, encoding, weights, input, expected, rows));
                bool Run(CancellationToken ct) => projection.TryProject(encoding, weights, input,
                    output.AsSpan(1, expected.Length), rows, bytes, ct);
                scheduler.Execute(ct =>
                {
                    AssertEx.Throws<OperationCanceledException>(() => Run(new(true)));
                    AssertEx.True(Run(ct));
                });
                AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(
                    MemoryMarshal.AsBytes(output.AsSpan(1, expected.Length))));
                AssertEx.True(float.IsNaN(output[0]) && float.IsNaN(output[^1]));
                AssertEx.Equal(0, scheduler.ActiveCompute);
            }
        }
    }

    internal static void Vocabulary(TestContext context)
    {
        DecoderQueue();
        var batch = new MarianVocabularyBatch();
        float[] hidden = new float[512];
        using var first = batch.Open();
        AssertEx.True(!first.TrySubmit(hidden));
        using var cancelled = batch.Open();
        using var second = batch.Open();
        hidden[0] = 11;
        AssertEx.True(first.TrySubmit(hidden));
        AssertEx.True(cancelled.TrySubmit(hidden));
        cancelled.Dispose();
        hidden[0] = 22;
        AssertEx.True(second.TrySubmit(hidden));
        AssertEx.True(batch.TryJoin(first) && batch.TryJoin(second));
        AssertEx.Equal(2, batch.Rows);
        AssertEx.Equal(11f, batch.Inputs[0]);
        AssertEx.Equal(22f, batch.Inputs[512]);
        batch.Leave(false);
        AssertEx.Equal(MarianVocabularyBatch.Pending, first.Result);
        batch.Leave(true);
        AssertEx.Equal(MarianVocabularyBatch.RetryIndividually, first.Result);
        AssertEx.Equal(MarianVocabularyBatch.RetryIndividually, second.Result);

        AssertEx.True(first.TrySubmit(hidden) && second.TrySubmit(hidden));
        AssertEx.True(batch.TryJoin(first));
        second.Dispose();
        using var replacement = batch.Open();
        AssertEx.True(replacement.TrySubmit(hidden));
        Fill(batch);
        batch.Leave(true);
        AssertEx.Equal(3, first.Result);
        AssertEx.Equal(MarianVocabularyBatch.Pending, replacement.Result);
        AssertEx.True(batch.TryJoin(replacement));
        AssertEx.Equal(1, batch.Rows);
        Fill(batch);
        batch.Leave(true);
        AssertEx.Equal(3, replacement.Result);

        var many = Enumerable.Range(0, MarianVocabularyBatch.Capacity + 1).Select(_ => batch.Open()).ToArray();
        foreach (var item in many[..^1]) AssertEx.True(item.TrySubmit(hidden));
        AssertEx.True(!many[^1].TrySubmit(hidden));
        AssertEx.True(batch.TryJoin(many[0]));
        Fill(batch);
        batch.Leave(true);
        AssertEx.Equal(64999, many[1].Result);
        foreach (var item in many) item.Dispose();

        static void Fill(MarianVocabularyBatch batch)
        {
            for (int col = batch.ClaimColumn(); col < MarianVocabularyBatch.Columns; col = batch.ClaimColumn())
            {
                int width = Math.Min(MarianVocabularyBatch.Chunk, MarianVocabularyBatch.Columns - col);
                var tile = new float[width * batch.Rows].AsSpan();
                tile.Fill(-10);
                if (col == 0) tile[3] = 2;
                if (col == MarianVocabularyBatch.Chunk) tile[0] = 2;
                if (col + width == MarianVocabularyBatch.Columns)
                {
                    tile[width - 1] = 100;
                    if (batch.Rows > 1) tile[2 * width - 2] = 3;
                }
                batch.Reduce(col, width, tile);
            }
        }
    }

    internal static void FilteredVocabulary(TestContext context)
    {
        const int width = MarianVocabularyBatch.HiddenSize;
        const int columns = VocabularyBatch.Chunk + 3;
        if (VocabularyFilter.StorageBytes(width, columns) == 0) return;

        var weights = new float[columns * width];
        // The unused 127 sets a unit quantization scale. Token 31 wins the
        // estimate (1.125 > 1), but the exact score for token 3 is 1.25.
        weights[3 * width] = 1.25f;
        weights[3 * width + 7] = 127;
        weights[31 * width] = 1.125f;
        // Token 4 also rounds down to 1. Its exact score ties the probe
        // and a token in the next chunk, so the lower ID must survive.
        weights[4 * width + 1] = 1.125f;
        weights[4 * width + 7] = 127;
        weights[30 * width + 1] = weights[VocabularyBatch.Chunk * width + 1] = 1.125f;
        weights[(columns - 2) * width + 2] = 1;
        weights[(columns - 1) * width + 2] = 2;

        var filter = Create(0, width, columns);
        Pack(filter, weights, false, default);
        var batch = new VocabularyBatch(width, columns, columns - 1);
        using var winner = batch.Open();
        using var tie = batch.Open();
        using var tail = batch.Open();
        var inputs = new float[3 * width];
        inputs[0] = inputs[width + 1] = inputs[2 * width + 2] = 1;
        AssertEx.True(winner.TrySubmit(inputs.AsSpan(0, width)));
        AssertEx.True(tie.TrySubmit(inputs.AsSpan(width, width)));
        AssertEx.True(tail.TrySubmit(inputs.AsSpan(2 * width, width)));
        AssertEx.True(batch.TryJoin(winner));
        filter.Prepare(batch.Inputs);
        Search(filter, weights, batch, columns - 1, default);
        batch.Leave(true);
        AssertEx.Equal(3, winner.Result);
        AssertEx.Equal(4, tie.Result);
        AssertEx.Equal(columns - 2, tail.Result);

#if NET10_0_OR_GREATER
        var single = new VocabularyBatch(width, columns, columns - 1);
        Filter(single) = filter;
        using var scheduler = new CpuScheduler(3, 0);
        using (var serial = single.Open(scheduler, 1)) AssertEx.True(serial.Workers is null);
        using var request = single.Open(scheduler, 2);
        bool Run(CancellationToken ct) => request.Workers!.TryRun(filter, weights, single, columns - 1, ct);
        scheduler.Execute(ct =>
        {
            AssertEx.True(request.TrySubmit(inputs.AsSpan(0, width)) && single.TryJoin(request));
            AssertEx.Throws<OperationCanceledException>(() => Run(new(true)));
            single.Leave(false);
            AssertEx.Equal(VocabularyBatch.RetryIndividually, request.Result);
            int[] expected = [3, 4, columns - 2];
            for (int row = 0; row < expected.Length; row++)
            {
                AssertEx.True(request.TrySubmit(inputs.AsSpan(row * width, width)) && single.TryJoin(request));
                AssertEx.True(Run(ct));
                single.Leave(true);
                AssertEx.Equal(expected[row], request.Result);
            }
        });
        AssertEx.Equal(0, scheduler.ActiveCompute);
        AssertEx.True(scheduler.HighWaterCompute <= 2);

        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_filter")]
        static extern ref VocabularyFilter? Filter(VocabularyBatch batch);
#endif
    }

    internal static void CenteredVocabulary(TestContext context)
    {
        const int width = 1024, columns = 257;
        if (VocabularyFilter.StorageBytes(width, columns) == 0) return;

        // The 256 sampled rows set the center. The unsampled tail row has
        // unit scale and distinct signed codes in both halves of the last vector.
        const float center = -64;
        var weights = new float[columns * width];
        Array.Fill(weights, center);
        ReadOnlySpan<sbyte> expected = [-1, 2, -3, 4, -5, 6, -7, -127];
        for (int i = 0; i < expected.Length; i++)
            weights[weights.Length - expected.Length + i] += expected[i];
        var filter = Create(0, width, columns);
        Pack(filter, weights, true, default);
        AssertEx.True(Valid(filter));
        var panel = Codes(filter).AsSpan(CodeStart(filter) + (columns - 1) * width, 32 * width);
        AssertEx.True(panel.Slice(panel.Length - 2 * 128, 4).SequenceEqual(expected[..4]));
        AssertEx.True(panel.Slice(panel.Length - 128, 4).SequenceEqual(expected[4..]));

        // Pack signed activations into the unsigned VNNI operand in lane order.
        var input = new float[width];
        for (int i = 0; i < expected.Length; i++) input[i] = expected[i];
        filter.Prepare(input);
        AssertEx.True(Ready(filter));
        var packed = MemoryMarshal.AsBytes(Activations(filter).AsSpan());
        for (int i = 0; i < expected.Length; i++)
            AssertEx.Equal(expected[i] + 128, (int)packed[i]);
        AssertEx.Equal(128, (int)packed[width - 1]);
        input[^1] = float.NaN;
        filter.Prepare(input);
        AssertEx.True(!Ready(filter));

        const float limit = center - 65536;
        foreach (float value in new[] { limit, MathF.BitDecrement(limit), float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            weights[^1] = value;
            filter = Create(0, width, columns);
            Pack(filter, weights, true, default);
            AssertEx.Equal(value == limit, Valid(filter), $"Unexpected filter eligibility for {value}.");
        }

        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_ready")]
        static extern ref bool Ready(VocabularyFilter filter);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_activations")]
        static extern ref sbyte[] Activations(VocabularyFilter filter);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_valid")]
        static extern ref bool Valid(VocabularyFilter filter);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_codes")]
        static extern ref sbyte[] Codes(VocabularyFilter filter);
        [UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_codeStart")]
        static extern ref int CodeStart(VocabularyFilter filter);
    }

    // Exercise the shared span kernels without requiring a full model file.
    [UnsafeAccessor(UnsafeAccessorKind.Constructor)]
    private static extern VocabularyFilter Create(int slot, int width, int columns);
    [UnsafeAccessor(UnsafeAccessorKind.Method, Name = "Pack")]
    private static extern void Pack(VocabularyFilter filter, ReadOnlySpan<float> weights, bool center, CancellationToken ct);
    [UnsafeAccessor(UnsafeAccessorKind.Method, Name = "Search")]
    private static extern void Search(VocabularyFilter filter, ReadOnlySpan<float> weights, VocabularyBatch batch, int count, CancellationToken ct);

    private static void DecoderQueue()
    {
        const int width = MarianVocabularyBatch.HiddenSize;
        const int permits = 2;
        var vocabulary = new MarianVocabularyBatch();
        using var first = vocabulary.Open();
        using var second = vocabulary.Open();
        AssertEx.True(!vocabulary.HasBacklog(permits));
        using var third = vocabulary.Open();
        AssertEx.True(vocabulary.HasBacklog(permits));

        var queue = new DecoderBatch();
        using var leaderCross = new TranslationKvBuffer(12 * width);
        using var leader = new DecoderBatch.Row(queue, leaderCross, 1, 6);
        using var cancelledCross = new TranslationKvBuffer(24 * width);
        using var cancelled = new DecoderBatch.Row(queue, cancelledCross, 2, 6);
        using var peerCross = new TranslationKvBuffer(36 * width);
        using var peer = new DecoderBatch.Row(queue, peerCross, 3, 6);
        leader.Prepare(15);
        for (int position = 0; position < 15; position++)
            leader.Self(5, 1, position, 1).Fill(position);
        leader.Self(5, 1, 15, 1).Fill(7);
        cancelled.Prepare(0);
        peer.Prepare(1);
        AssertEx.True(leader.Submit() && cancelled.Submit() && peer.Submit());
        int rows = leader.Claim().Length;
        AssertEx.Equal(3, rows);
        AssertEx.True(peer.Claim().IsEmpty);
        AssertEx.Equal(DecoderBatch.Stage.Computing, peer.Status);

        // Losing a peer drops demand to the permit count while the remaining rows are in flight.
        var abandoned = cancelled.Hidden;
        abandoned[0] = 19;
        cancelled.Dispose();
        second.Dispose();
        AssertEx.True(!vocabulary.HasBacklog(permits));
        var output = new float[rows * width];
        output[0] = 11;
        output[width] = 22;
        output[2 * width] = 33;
        leader.Publish(rows, output);
        AssertEx.Equal(DecoderBatch.Stage.Closed, cancelled.Status);
        AssertEx.Equal(0f, abandoned[0]);
        AssertEx.Equal(0, cancelled.Hidden.Length);
        AssertEx.Equal(DecoderBatch.Stage.Ready, leader.Status);
        AssertEx.Equal(DecoderBatch.Stage.Ready, peer.Status);
        AssertEx.Equal(11f, leader.Hidden[0]);
        AssertEx.Equal(33f, peer.Hidden[0]);
        leader.Commit();
        peer.Commit();
        AssertEx.Equal(16, leader.Synced);

        // Re-enter after individual steps and check the last head across all KV blocks.
        using var replacement = vocabulary.Open();
        AssertEx.True(vocabulary.HasBacklog(permits));
        leader.Prepare(159);
        for (int position = 16; position < 159; position++)
            leader.Self(5, 1, position, 1).Fill(position);
        var heads = new float[160 * width];
        DecoderBatch.Gather(leader, 5, 1, Enumerable.Range(0, width).Select(i => (float)i).ToArray(), heads);
        AssertEx.Equal(7f, heads[(7 * 160 + 7) * 64]);
        AssertEx.Equal(8f, heads[(7 * 160 + 8) * 64]);
        AssertEx.Equal(7f, heads[(7 * 160 + 15) * 64]);
        AssertEx.Equal(16f, heads[(7 * 160 + 16) * 64]);
        AssertEx.Equal(158f, heads[(7 * 160 + 158) * 64]);
        AssertEx.Equal(511f, heads[^1]);

        using var retryCross = new TranslationKvBuffer(12 * width);
        using var retry = new DecoderBatch.Row(queue, retryCross, 1, 6);
        retry.Prepare(0);
        AssertEx.True(leader.Submit() && retry.Submit());
        rows = retry.Claim().Length;
        AssertEx.Equal(2, rows);
        retry.Publish(rows, default);
        AssertEx.Equal(DecoderBatch.Stage.Retry, leader.Status);
        AssertEx.Equal(DecoderBatch.Stage.Retry, retry.Status);
        AssertEx.Equal(16, leader.Synced);

        // A cancelled waiter must leave the other row free to replay on its own.
        using var waiterCross = new TranslationKvBuffer(12 * width);
        using var waiter = new DecoderBatch.Row(queue, waiterCross, 1, 6);
        waiter.Prepare(0);
        peer.Prepare(2);
        AssertEx.True(peer.Submit() && waiter.Submit());
        waiter.Dispose();
        AssertEx.True(peer.Claim().IsEmpty);
        AssertEx.Equal(DecoderBatch.Stage.Retry, peer.Status);
    }
}
