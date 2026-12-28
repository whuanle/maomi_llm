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
        value[^1] = float.NaN;
        Check.Throws<ArgumentException>(() => M2M100DecoderAttention.Run(cpu, query, key, value,
            actual, scratch, MaximumSourceTokens, default), "nonfinite decoder values");
        Console.WriteLine("PASS decoder attention output and score bits, tails, cancellation and nonfinite input");

        static bool Equal(float[] a, float[] b) =>
            MemoryMarshal.AsBytes(a.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(b.AsSpan()));
    }
}
