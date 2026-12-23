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

    // Same erf polynomial as Gelu, evaluated in eight FP32 lanes.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void GeluFloat(Span<float> values, CancellationToken ct)
    {
        for (int i = 0; i < values.Length; i += 8)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            var x = Vector256.Create(values[i..]);
            var z = Vector256.Abs(x) * .70710678f;
            var t = Vector256<float>.One / Fma.MultiplyAdd(z, Vector256.Create(.3275911f), Vector256<float>.One);
            var exp = ExpFloat(-z * z);
            var poly = Fma.MultiplyAdd(Vector256.Create(1.061405429f), t, Vector256.Create(-1.453152027f));
            poly = Fma.MultiplyAdd(poly, t, Vector256.Create(1.421413741f));
            poly = Fma.MultiplyAdd(poly, t, Vector256.Create(-.284496736f));
            poly = Fma.MultiplyAdd(poly, t, Vector256.Create(.254829592f));
            var erfc = poly * t * exp;
            var tail = Avx.BlendVariable(Vector256.Create(2f) - erfc, erfc, x);
            (x * .5f * tail).CopyTo(values[i..]);
        }
    }

    // Model FP32 policy only. Reduce nonpositive inputs to +/- ln(2)/2
    // and build 2^k from the normal FP32 exponent. Mask underflow to zero.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> ExpFloat(Vector256<float> x)
    {
        var k = Avx.RoundToNearestInteger(x * 1.44269504f);
        var r = Fma.MultiplyAddNegated(k, Vector256.Create(.693359375f), x);
        r = Fma.MultiplyAddNegated(k, Vector256.Create(-.00021219444f), r);
        var bits = Avx2.ShiftLeftLogical(Avx.ConvertToVector256Int32(k) + Vector256.Create(127), 23);
        var poly = Vector256.Create(1f / 720);
        poly = Fma.MultiplyAdd(poly, r, Vector256.Create(1f / 120));
        poly = Fma.MultiplyAdd(poly, r, Vector256.Create(1f / 24));
        poly = Fma.MultiplyAdd(poly, r, Vector256.Create(1f / 6));
        poly = Fma.MultiplyAdd(poly, r, Vector256.Create(0.5f));
        poly = Fma.MultiplyAdd(poly, r, Vector256<float>.One);
        poly = Fma.MultiplyAdd(poly, r, Vector256<float>.One);
        return Vector256.AndNot(poly * bits.AsSingle(), Vector256.LessThan(k, Vector256.Create(-126f)));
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
