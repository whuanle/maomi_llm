using Maomi.LLM.Runtime.Models;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using static Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100Profile;

static partial class Suite
{
    internal static void CheckDecoderAttention()
    {
        var cpu = CpuKernelDispatch.Prepare();
        var random = new Random(20261228);
        float[] Values(int count) => Enumerable.Range(0, count).Select(_ => random.NextSingle() - .5f).ToArray();
        var query = Values(HiddenSize);
        var key = Values(MaximumSourceTokens * HiddenSize);
        var value = Values(key.Length);
        query[0] = key[0] = float.MaxValue;
        var expected = new float[HiddenSize];
        var actual = new float[HiddenSize];
        var scores = Values(MaximumSourceTokens + 1);
        var scratch = scores.ToArray();
        foreach (int keys in new[] { 1, 3, 4, 5, 6, 7, 64, 65, 159, MaximumNewTokens, MaximumSourceTokens })
        {
            int length = keys * HiddenSize;
            TransformerKernels.Attention(query, key.AsSpan(0, length), value.AsSpan(0, length), default,
                expected, scores, AttentionHeads, 1, keys, HeadWidth, 0, false, .125f);
            M2M100DecoderAttention.Run(cpu, query, key.AsSpan(0, length), value.AsSpan(0, length),
                actual, scratch, keys, default);
            Check.Equal(true, Equal(expected, actual) && Equal(scores, scratch), $"decoder attention bits with {keys} keys");
        }
        Check.Throws<OperationCanceledException>(() => M2M100DecoderAttention.Run(cpu, query, key, value,
            actual, scratch, MaximumSourceTokens, new(true)), "cancelled decoder attention");
        if (cpu.Mode == CpuKernelMode.Avx2 && System.Runtime.Intrinsics.X86.Avx2.IsSupported)
        {
            using var cross = new TranslationKvBuffer(2 * HiddenSize);
            using var row = new DecoderBatch.Row(new DecoderBatch(), cross, 1, 2);
            var kh = new float[MaximumNewTokens * HiddenSize];
            var vh = new float[kh.Length];
            foreach (int keys in new[] { 4, 7, 8, 9, 10, 11, 12, 15, 16, 65, 159, MaximumNewTokens })
            {
                row.Prepare(keys - 1);
                for (int i = 0; i < keys - 1; i++)
                {
                    key.AsSpan(i * HiddenSize, HiddenSize).CopyTo(row.Self(1, 0, i, 1));
                    value.AsSpan(i * HiddenSize, HiddenSize).CopyTo(row.Self(1, 1, i, 1));
                }
                int offset = (keys - 1) * HiddenSize;
                var currentKey = key.AsSpan(offset, HiddenSize);
                var currentValue = value.AsSpan(offset, HiddenSize);
                int length = keys * HiddenSize;
                M2M100DecoderAttention.RunSelf(row, 1, query, currentKey, currentValue, actual, scratch, default);
                Check.Equal(true, row.Self(1, 0, keys - 1, 1).SequenceEqual(currentKey) &&
                    row.Self(1, 1, keys - 1, 1).SequenceEqual(currentValue), "mirror holds new KV");
                DecoderBatch.Gather(row, 1, 0, currentKey, kh);
                DecoderBatch.Gather(row, 1, 1, currentValue, vh);
                TransformerKernels.Attention(query, kh.AsSpan(0, length), vh.AsSpan(0, length), default,
                    expected, scores, AttentionHeads, 1, keys, HeadWidth, 0, false, .125f);
                Check.Equal(true, Equal(expected, actual) && Equal(scores, scratch), $"direct KV bits with {keys} keys");
            }
            Check.Throws<OperationCanceledException>(() => M2M100DecoderAttention.RunSelf(row, 1, query,
                query, query, actual, scratch, new(true)), "cancelled mirror attention");
            row.Self(1, 0, 8, 1)[0] = float.NaN;
            Check.Throws<ArgumentException>(() => M2M100DecoderAttention.RunSelf(row, 1, query,
                query, query, actual, scratch, default), "nonfinite mirror key");
        }
        value[^1] = float.NaN;
        Check.Throws<ArgumentException>(() => M2M100DecoderAttention.Run(cpu, query, key, value,
            actual, scratch, MaximumSourceTokens, default), "nonfinite decoder values");
        Console.WriteLine("PASS decoder attention output and score bits, tails, cancellation and nonfinite input");

        static bool Equal(float[] a, float[] b) =>
            MemoryMarshal.AsBytes(a.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(b.AsSpan()));
    }
}
