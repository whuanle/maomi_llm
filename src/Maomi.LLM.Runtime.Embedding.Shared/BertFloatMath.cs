using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Embedding;

// Called under PackedProjection.Supported(cpu), never on the scalar path.
internal static class BertFloatMath
{
    // exp(x), x <= 0. Round x/log(2) to n, reduce to [-log(2)/2,log(2)/2],
    // evaluate through degree seven, then scale by a normal power of two.
    // Values below exp(-87) are negligible for both softmax and erf.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> ExpNegative(Vector256<float> x)
    {
        var n = Avx.RoundToNearestInteger(Avx.Max(x, Vector256.Create(-87f)) * 1.4426950408889634f);
        var r = Fma.MultiplyAdd(n, Vector256.Create(-.693145751953125f), Avx.Max(x, Vector256.Create(-87f)));
        r = Fma.MultiplyAdd(n, Vector256.Create(-1.4286068203094172e-6f), r);
        var p = Fma.MultiplyAdd(r, Vector256.Create(1f / 5040), Vector256.Create(1f / 720));
        p = Fma.MultiplyAdd(r, p, Vector256.Create(1f / 120));
        p = Fma.MultiplyAdd(r, p, Vector256.Create(1f / 24));
        p = Fma.MultiplyAdd(r, p, Vector256.Create(1f / 6));
        p = Fma.MultiplyAdd(r, p, Vector256.Create(.5f));
        p = Fma.MultiplyAdd(r, p, Vector256.Create(1f));
        p = Fma.MultiplyAdd(r, p, Vector256.Create(1f));
        var scale = ((Avx.ConvertToVector256Int32(n) + Vector256.Create(127)) << 23).AsSingle();
        return Avx.And(Vector256.GreaterThanOrEqual(x, Vector256.Create(-87f)), p * scale);
    }

    // Same Abramowitz-Stegun 7.1.26 expression as the scalar reference.
    // Use erfc directly on the negative tail to avoid subtractive cancellation.
    internal static void Gelu(ReadOnlySpan<float> input, Span<float> output, CancellationToken ct)
    {
        if (input.Length != output.Length || input.Overlaps(output) || input.Length % 8 != 0)
        {
            TransformerKernels.GeluErf(input, output, ct);
            return;
        }
        for (int i = 0; i < input.Length; i += 8)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            var x = Vector256.Create(input.Slice(i, 8));
            if (!Vector256.LessThanOrEqualAll(Vector256.Abs(x), Vector256.Create(float.MaxValue)))
            {
                TransformerKernels.GeluErf(input, output, ct);
                return;
            }
            Gelu(x).CopyTo(output[i..]);
        }
        ct.ThrowIfCancellationRequested();
    }

    // The caller has already checked the full row and bias dimensions.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static bool TryActivate(Span<float> row, ReadOnlySpan<float> bias, CancellationToken ct)
    {
        for (int i = 0; i < row.Length; i += 8)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            var x = Vector256.Create(row[i..]) + Vector256.Create(bias[i..]);
            if (!Vector256.LessThanOrEqualAll(Vector256.Abs(x), Vector256.Create(float.MaxValue)))
                return false;
            Gelu(x).CopyTo(row[i..]);
        }
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Gelu(Vector256<float> x)
    {
        var z = Vector256.Abs(x) * .7071067811865475f;
        var t = Vector256.Create(1f) / Fma.MultiplyAdd(z, Vector256.Create(.3275911f), Vector256.Create(1f));
        var p = Fma.MultiplyAdd(t, Vector256.Create(1.061405429f), Vector256.Create(-1.453152027f));
        p = Fma.MultiplyAdd(t, p, Vector256.Create(1.421413741f));
        p = Fma.MultiplyAdd(t, p, Vector256.Create(-.284496736f));
        p = Fma.MultiplyAdd(t, p, Vector256.Create(.254829592f));
        var erfc = t * p * ExpNegative(-z * z);
        var factor = Avx.BlendVariable(Vector256.Create(2f) - erfc, erfc, x);
        return x * .5f * factor;
    }
}
