#if NET9_0_OR_GREATER
using System.Runtime.Intrinsics;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

internal static class ForegroundSigmoid
{
    // The DB consumer accepts only p > .2. Sigmoid(-1.5) < .183, so a whole
    // background vector can be cleared without changing any connected component
    // or foreground score. Mixed vectors keep the original eight-lane operation.
    internal static void Run(ReadOnlySpan<float> logits, Span<float> map, CancellationToken ct)
    {
        if (logits.Length != map.Length || logits.Length % 8 != 0)
            throw new ArgumentException("Expected a padded detector map.");
        var cutoff = Vector256.Create(-1.5f);
        for (int i = 0; i < logits.Length; i += 8)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            var x = Vector256.Create(logits.Slice(i, 8));
            if (Vector256.LessThanOrEqualAll(x, cutoff))
            {
                Vector256<float>.Zero.CopyTo(map[i..]);
                continue;
            }
            var e = Vector256.Exp(-Vector256.Abs(x));
            var numerator = Vector256.ConditionalSelect(Vector256.LessThan(x, Vector256<float>.Zero), e, Vector256<float>.One);
            (numerator / (Vector256<float>.One + e)).CopyTo(map[i..]);
        }
    }
}
#endif
