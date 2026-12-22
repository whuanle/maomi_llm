using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

internal static class VerdictDot
{
    // Callers bound a 3-row by 4-column tile. Width is 384 or 1536,
    // so every input load and each four-float result store is complete.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Tile(ref readonly float weights, ref readonly float input, ref float output, int width, int stride)
    {
        ref float x = ref Unsafe.AsRef(in input);
        ref float w = ref Unsafe.AsRef(in weights);
        ref float y = ref Unsafe.Add(ref x, width);
        ref float z = ref Unsafe.Add(ref y, width);
        ref float w1 = ref Unsafe.Add(ref w, width);
        ref float w2 = ref Unsafe.Add(ref w1, width);
        ref float w3 = ref Unsafe.Add(ref w2, width);
        Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
        Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
        for (nuint k = 0; k < (nuint)width; k += 8)
        {
            var a = Vector256.LoadUnsafe(ref x, k);
            var b = Vector256.LoadUnsafe(ref y, k);
            var c = Vector256.LoadUnsafe(ref z, k);
            var v = Vector256.LoadUnsafe(ref w, k);
            a0 = Fma.MultiplyAdd(v, a, a0);
            b0 = Fma.MultiplyAdd(v, b, b0);
            c0 = Fma.MultiplyAdd(v, c, c0);
            v = Vector256.LoadUnsafe(ref w1, k);
            a1 = Fma.MultiplyAdd(v, a, a1);
            b1 = Fma.MultiplyAdd(v, b, b1);
            c1 = Fma.MultiplyAdd(v, c, c1);
            v = Vector256.LoadUnsafe(ref w2, k);
            a2 = Fma.MultiplyAdd(v, a, a2);
            b2 = Fma.MultiplyAdd(v, b, b2);
            c2 = Fma.MultiplyAdd(v, c, c2);
            v = Vector256.LoadUnsafe(ref w3, k);
            a3 = Fma.MultiplyAdd(v, a, a3);
            b3 = Fma.MultiplyAdd(v, b, b3);
            c3 = Fma.MultiplyAdd(v, c, c3);
        }
        Sum(a0, a1, a2, a3).StoreUnsafe(ref output);
        Sum(b0, b1, b2, b3).StoreUnsafe(ref output, (nuint)stride);
        Sum(c0, c1, c2, c3).StoreUnsafe(ref output, 2 * (nuint)stride);
    }

    // Transpose four dot products and add lanes in MappedLinear's original order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Sum(Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        var ab0 = Avx.UnpackLow(a, b);
        var ab1 = Avx.UnpackHigh(a, b);
        var cd0 = Avx.UnpackLow(c, d);
        var cd1 = Avx.UnpackHigh(c, d);
        var x0 = Avx.Shuffle(ab0, cd0, 0x44);
        var x1 = Avx.Shuffle(ab0, cd0, 0xee);
        var x2 = Avx.Shuffle(ab1, cd1, 0x44);
        var x3 = Avx.Shuffle(ab1, cd1, 0xee);
        return Vector128<float>.Zero + x0.GetLower() + x1.GetLower() + x2.GetLower() + x3.GetLower()
            + x0.GetUpper() + x1.GetUpper() + x2.GetUpper() + x3.GetUpper();
    }
}
