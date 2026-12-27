#if NET11_0
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

internal static class Probability
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Run(ReadOnlySpan<float> input, Span<float> output, int start, int end, CancellationToken ct)
    {
        for (int row = start; row < end; row++)
        {
            ct.ThrowIfCancellationRequested();
            for (int i = row * 640; i < (row + 1) * 640; i += 8)
            {
                var v = Vector256.Create(input.Slice(i, 8));
                var e = ExpNegativeAbs(v);
                var numerator = Vector256.ConditionalSelect(
                    Vector256.LessThan(v, Vector256<float>.Zero), e, Vector256<float>.One);
                (numerator / (Vector256<float>.One + e)).CopyTo(output[i..]);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> ExpNegativeAbs(Vector256<float> value)
    {
        var x = -Vector256.Abs(value);
        // Delegate the entire vector for underflow, infinities or NaNs.
        return Vector256.GreaterThanOrEqualAll(x, Vector256.Create(-87f))
            ? Vector256.Create(Exp(x.GetLower()), Exp(x.GetUpper()))
            : Vector256.Exp(x);
    }

    // Match .NET 11 VectorMath.ExpSingle on [-87, 0] without a separately tiered
    // call per eight pixels. Keep the range reduction and all five FMAs in FP64.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Exp(Vector128<float> x)
    {
        var scaled = Avx.ConvertToVector256Double(x) * 1.4426950408889634;
        // Adding 1.5 * 2^52 rounds scaled to an integer in the low bits.
        // Evaluate 2^f on the remainder and restore the integer exponent.
        var shift = Vector256.Create(6755399441055744.0);
        var exponent = scaled + shift;
        var f = scaled - (exponent - shift);
        var square = f * f;
        var high = Fma.MultiplyAdd(Vector256.Create(0.001341000536524434), f, Vector256.Create(0.009676036358193323));
        var middle = Fma.MultiplyAdd(Vector256.Create(0.05550297297702539), f, Vector256.Create(0.2402210737432219));
        var low = Fma.MultiplyAdd(f, Vector256.Create(0.6931472254087585), Vector256.Create(1.0000000754895704));
        var polynomial = Fma.MultiplyAdd(square * square, high, Fma.MultiplyAdd(square, middle, low));
        var result = polynomial.AsUInt64() + Avx2.ShiftLeftLogical(exponent.AsUInt64(), 52);
        return Avx.ConvertToVector128Single(result.AsDouble());
    }
}
#endif
