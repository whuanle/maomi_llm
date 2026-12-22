using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

internal static class VerdictActivation
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Gelu(Span<float> values, bool fma, CancellationToken ct)
    {
        // The projection has already checked the inputs for finiteness.
        // Match GeluErf's double-precision polynomial and negative tail.
        for (int i = 0; i < values.Length; i += 4)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            var x = Avx.ConvertToVector256Double(Vector128.Create(values.Slice(i, 4)));
            var z = Vector256.Abs(x) / Math.Sqrt(2);
            var t = Vector256<double>.One / (Vector256<double>.One + .3275911 * z);
            var exponent = -z * z;
            var exp = fma ? ExpNegative(exponent) : Vector256.Create(Math.Exp(exponent[0]), Math.Exp(exponent[1]),
                Math.Exp(exponent[2]), Math.Exp(exponent[3]));
            var poly = ((((1.061405429 * t - Vector256.Create(1.453152027)) * t + Vector256.Create(1.421413741))
                * t - Vector256.Create(.284496736)) * t + Vector256.Create(.254829592)) * t;
            var erfc = poly * exp;
            var tail = Avx.BlendVariable(Vector256.Create(2d) - erfc, erfc, x);
            var result = Vector256.ConditionalSelect(Vector256.Equals(x, Vector256<double>.Zero), Vector256<double>.Zero, x * .5 * tail);
            Avx.ConvertToVector128Single(result).CopyTo(values[i..]);
        }
    }

    // Reduce x = k * ln(2) + r to |r| <= ln(2)/2. The degree-13
    // Taylor remainder on this interval is below 6e-18.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<double> ExpNegative(Vector256<double> x)
    {
        if (!Fma.IsSupported || !Vector256.GreaterThanAll(x, Vector256.Create(-700d)))
            return Vector256.Create(Math.Exp(x[0]), Math.Exp(x[1]), Math.Exp(x[2]), Math.Exp(x[3]));
        var k = Avx.RoundToNearestInteger(x * 1.4426950408889634);
        var r = Fma.MultiplyAddNegated(k, Vector256.Create(0.6931471805599453), x);
        r = Fma.MultiplyAddNegated(k, Vector256.Create(2.3190468138462996e-17), r);
        var scale = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int64(Avx.ConvertToVector128Int32(k))
            + Vector256.Create(1023L), 52).AsDouble();
        var square = r * r;
        var even = Vector256.Create(1d / 479001600);
        var odd = Vector256.Create(1d / 6227020800);
        even = Fma.MultiplyAdd(even, square, Vector256.Create(1d / 3628800));
        odd = Fma.MultiplyAdd(odd, square, Vector256.Create(1d / 39916800));
        even = Fma.MultiplyAdd(even, square, Vector256.Create(1d / 40320));
        odd = Fma.MultiplyAdd(odd, square, Vector256.Create(1d / 362880));
        even = Fma.MultiplyAdd(even, square, Vector256.Create(1d / 720));
        odd = Fma.MultiplyAdd(odd, square, Vector256.Create(1d / 5040));
        even = Fma.MultiplyAdd(even, square, Vector256.Create(1d / 24));
        odd = Fma.MultiplyAdd(odd, square, Vector256.Create(1d / 120));
        even = Fma.MultiplyAdd(even, square, Vector256.Create(0.5));
        odd = Fma.MultiplyAdd(odd, square, Vector256.Create(1d / 6));
        even = Fma.MultiplyAdd(even, square, Vector256<double>.One);
        odd = Fma.MultiplyAdd(odd, square, Vector256<double>.One);
        return Fma.MultiplyAdd(odd, r, even) * scale;
    }
}
