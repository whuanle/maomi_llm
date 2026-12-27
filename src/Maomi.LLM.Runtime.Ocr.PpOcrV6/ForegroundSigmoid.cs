#if NET9_0_OR_GREATER
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

internal static class ForegroundSigmoid
{
    // The DB consumer accepts only p > .2. Sigmoid(-1.5) < .183, so a whole
    // background vector can be cleared without changing any connected component
    // or foreground score. Mixed vectors keep the original eight-lane operation.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Run(ReadOnlySpan<float> logits, Span<float> map, CancellationToken ct)
    {
        if (logits.Length != map.Length || logits.Length % 8 != 0)
            throw new ArgumentException("Expected a padded detector map.");
        var cutoff = Vector256.Create(-1.5f);
#if NET11_0
        bool inline = Avx2.IsSupported && Fma.IsSupported && Environment.Version.Major == 11;
#endif
        for (int i = 0; i < logits.Length; i += 8)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            var x = Vector256.Create(logits.Slice(i, 8));
            if (Vector256.LessThanOrEqualAll(x, cutoff))
            {
                Vector256<float>.Zero.CopyTo(map[i..]);
                continue;
            }
#if NET11_0
            var e = inline ? Tiny.Det.Fp32.Probability.ExpNegativeAbs(x) : Vector256.Exp(-Vector256.Abs(x));
#else
            var e = Vector256.Exp(-Vector256.Abs(x));
#endif
            var numerator = Vector256.ConditionalSelect(Vector256.LessThan(x, Vector256<float>.Zero), e, Vector256<float>.One);
            (numerator / (Vector256<float>.One + e)).CopyTo(map[i..]);
        }
    }
}
#endif
