using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

internal static class Tile24
{
    internal const int Tile = 24;
    internal static float[] Pack(ReadOnlySpan<float> weights, ReadOnlySpan<float> bias, int inputs, int outputs)
    {
        if (outputs % 4 != 0 || weights.Length != inputs * outputs || bias.Length != outputs)
            throw new ArgumentException("Expected OIHW weights and one bias per output.");
        // [output group][bias, channel 0, ..., channel K-1][four filters].
        // All four broadcasts in a reduction step read one contiguous 16-byte record.
        var packed = new float[outputs * (inputs + 1)];
        int p = 0;
        for (int o = 0; o < outputs; o += 4)
        {
            bias.Slice(o, 4).CopyTo(packed.AsSpan(p));
            p += 4;
            for (int i = 0; i < inputs; i++)
                for (int j = 0; j < 4; j++)
                    packed[p++] = weights[(o + j) * inputs + i];
        }
        return packed;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static unsafe void Project(float* src, float* w, float* dst, int inputs, int outputs, int stride, bool relu = false, float* skip = null)
    {
        // 12 accumulators, three pixel vectors and one broadcast fit in 16 YMM registers.
        // Channels are traversed in the original order, starting with the bias.
        float* end = src + Tile * inputs;
        for (int o = 0; o < outputs; o += 4)
        {
            var a0 = Avx.BroadcastScalarToVector256(w);
            var a1 = Avx.BroadcastScalarToVector256(w + 1);
            var a2 = Avx.BroadcastScalarToVector256(w + 2);
            var a3 = Avx.BroadcastScalarToVector256(w + 3);
            var b0 = a0; var b1 = a1; var b2 = a2; var b3 = a3;
            var c0 = a0; var c1 = a1; var c2 = a2; var c3 = a3;
            w += 4;
            for (float* p = src; p < end; p += Tile, w += 4)
            {
                var a = Avx.LoadVector256(p);
                var b = Avx.LoadVector256(p + 8);
                var c = Avx.LoadVector256(p + 16);
                var weight = Avx.BroadcastScalarToVector256(w);
                a0 = Fma.MultiplyAdd(a, weight, a0);
                b0 = Fma.MultiplyAdd(b, weight, b0);
                c0 = Fma.MultiplyAdd(c, weight, c0);
                weight = Avx.BroadcastScalarToVector256(w + 1);
                a1 = Fma.MultiplyAdd(a, weight, a1);
                b1 = Fma.MultiplyAdd(b, weight, b1);
                c1 = Fma.MultiplyAdd(c, weight, c1);
                weight = Avx.BroadcastScalarToVector256(w + 2);
                a2 = Fma.MultiplyAdd(a, weight, a2);
                b2 = Fma.MultiplyAdd(b, weight, b2);
                c2 = Fma.MultiplyAdd(c, weight, c2);
                weight = Avx.BroadcastScalarToVector256(w + 3);
                a3 = Fma.MultiplyAdd(a, weight, a3);
                b3 = Fma.MultiplyAdd(b, weight, b3);
                c3 = Fma.MultiplyAdd(c, weight, c3);
            }
            // The input tile is still hot. Add it after the last rounded FMA
            // in graph order to avoid a full NCHW read and write pass.
            if (skip != null)
            {
                float* q = skip + o * Tile;
                a0 = Avx.LoadVector256(q + 0) + a0;
                b0 = Avx.LoadVector256(q + 8) + b0;
                c0 = Avx.LoadVector256(q + 16) + c0;
                a1 = Avx.LoadVector256(q + 24) + a1;
                b1 = Avx.LoadVector256(q + 32) + b1;
                c1 = Avx.LoadVector256(q + 40) + c1;
                a2 = Avx.LoadVector256(q + 48) + a2;
                b2 = Avx.LoadVector256(q + 56) + b2;
                c2 = Avx.LoadVector256(q + 64) + c2;
                a3 = Avx.LoadVector256(q + 72) + a3;
                b3 = Avx.LoadVector256(q + 80) + b3;
                c3 = Avx.LoadVector256(q + 88) + c3;
            }
            if (relu)
            {
                a0 = Positive(a0); b0 = Positive(b0); c0 = Positive(c0);
                a1 = Positive(a1); b1 = Positive(b1); c1 = Positive(c1);
                a2 = Positive(a2); b2 = Positive(b2); c2 = Positive(c2);
                a3 = Positive(a3); b3 = Positive(b3); c3 = Positive(c3);
            }
            float* row = dst + o * stride;
            Store(row, a0, b0, c0);
            Store(row + stride, a1, b1, c1);
            Store(row + stride * 2, a2, b2, c2);
            Store(row + stride * 3, a3, b3, c3);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Store(float* row, Vector256<float> a, Vector256<float> b, Vector256<float> c)
    {
        Avx.Store(row, a);
        Avx.Store(row + 8, b);
        Avx.Store(row + 16, c);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Positive(Vector256<float> value) =>
        Vector256.ConditionalSelect(Vector256.LessThanOrEqual(value, Vector256<float>.Zero), Vector256<float>.Zero, value);
}
