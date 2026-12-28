using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed partial class YoloV8Convolution
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Activate512(float* output, float* skip, int width, int stride, int channels)
    {
        for (int i = 0; i < width; i++, output += stride)
        {
            for (nint c = 0; c < channels; c += 16)
            {
                var value = Vector512.Load(output + c);
                if (Vector512.GreaterThanAny(Vector512.Abs(value), Vector512.Create(87f)))
                {
                    // Keep the same eight-lane fallback groups as AVX2.
                    ActivateExtreme(output + c, skip == null ? null : skip + c);
                    continue;
                }
                value *= Vector512<float>.One / (Vector512<float>.One + ExpNormal(-value));
                if (skip != null) value += Vector512.Load(skip + c);
                value.Store(output + c);
            }
            if (skip != null) skip += stride;
        }
    }

    // Same nearest-even range reduction and FMA order as the 256-bit path.
    // For |x| <= 87 the factor 2^n is normal and Scale applies it directly.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> ExpNormal(Vector512<float> x)
    {
        var n = Avx512F.RoundScale(x * Vector512.Create(1.4426950408889634f), 0);
        var r = Avx512F.FusedMultiplyAdd(n, Vector512.Create(-0.693145751953125f), x);
        r = Avx512F.FusedMultiplyAdd(n, Vector512.Create(-1.428606765330187e-6f), r);
        var p = Avx512F.FusedMultiplyAdd(r, Vector512.Create(1f / 5040), Vector512.Create(1f / 720));
        p = Avx512F.FusedMultiplyAdd(r, p, Vector512.Create(1f / 120));
        p = Avx512F.FusedMultiplyAdd(r, p, Vector512.Create(1f / 24));
        p = Avx512F.FusedMultiplyAdd(r, p, Vector512.Create(1f / 6));
        p = Avx512F.FusedMultiplyAdd(r, p, Vector512.Create(0.5f));
        p = Avx512F.FusedMultiplyAdd(r, p, Vector512<float>.One);
        p = Avx512F.FusedMultiplyAdd(r, p, Vector512<float>.One);
        return Avx512F.Scale(p, n);
    }

    // Every direct convolution in the fixed plan has a width divisible by ten.
    // Reuse the existing 16-channel panel over ten pixels without overlapping
    // the last tile. Keep the AVX2 kernel's partial sums and bias order.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Direct512(float* input, int step, int row, int pixel, int channels,
        float* weights, float* bias, float* output, int stride, int kernel)
    {
        var sum0 = Vector512<float>.Zero;
        var sum1 = sum0;
        var sum2 = sum0;
        var sum3 = sum0;
        var sum4 = sum0;
        var sum5 = sum0;
        var sum6 = sum0;
        var sum7 = sum0;
        var sum8 = sum0;
        var sum9 = sum0;
        int columns = pixel == channels ? 1 : kernel;
        int inner = pixel == channels ? kernel * channels : channels;
        for (int y = 0; y < kernel; y++)
        for (int x = 0; x < columns; x++)
        {
            float* p0 = input + y * row + x * pixel;
            float* p1 = p0 + step;
            float* p2 = p1 + step;
            float* p3 = p2 + step;
            float* p4 = p3 + step;
            float* p5 = p4 + step;
            float* p6 = p5 + step;
            float* p7 = p6 + step;
            float* p8 = p7 + step;
            float* p9 = p8 + step;
            for (nint i = 0; i < inner; i++, weights += 16)
            {
                var w = Vector512.Load(weights);
                sum0 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p0[i]), sum0);
                sum1 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p1[i]), sum1);
                sum2 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p2[i]), sum2);
                sum3 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p3[i]), sum3);
                sum4 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p4[i]), sum4);
                sum5 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p5[i]), sum5);
                sum6 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p6[i]), sum6);
                sum7 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p7[i]), sum7);
                sum8 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p8[i]), sum8);
                sum9 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p9[i]), sum9);
            }
        }
        if (bias == null)
        {
            sum0 += Vector512.Load(output);
            sum1 += Vector512.Load(output + stride);
            sum2 += Vector512.Load(output + 2 * stride);
            sum3 += Vector512.Load(output + 3 * stride);
            sum4 += Vector512.Load(output + 4 * stride);
            sum5 += Vector512.Load(output + 5 * stride);
            sum6 += Vector512.Load(output + 6 * stride);
            sum7 += Vector512.Load(output + 7 * stride);
            sum8 += Vector512.Load(output + 8 * stride);
            sum9 += Vector512.Load(output + 9 * stride);
        }
        else
        {
            var offset = Vector512.Load(bias);
            sum0 += offset;
            sum1 += offset;
            sum2 += offset;
            sum3 += offset;
            sum4 += offset;
            sum5 += offset;
            sum6 += offset;
            sum7 += offset;
            sum8 += offset;
            sum9 += offset;
        }
        sum0.Store(output);
        sum1.Store(output + stride);
        sum2.Store(output + 2 * stride);
        sum3.Store(output + 3 * stride);
        sum4.Store(output + 4 * stride);
        sum5.Store(output + 5 * stride);
        sum6.Store(output + 6 * stride);
        sum7.Store(output + 7 * stride);
        sum8.Store(output + 8 * stride);
        sum9.Store(output + 9 * stride);
    }

    // Both panels consume the same ten input positions, with the same
    // reduction boundaries as Direct512. Broadcast each input just once.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void DirectPair512(float* input, int step, int channels, float* weights,
        float* nextWeights, float* bias, float* output, int stride)
    {
        var sum0 = Vector512<float>.Zero;
        var sum1 = sum0;
        var sum2 = sum0;
        var sum3 = sum0;
        var sum4 = sum0;
        var sum5 = sum0;
        var sum6 = sum0;
        var sum7 = sum0;
        var sum8 = sum0;
        var sum9 = sum0;
        var next0 = sum0;
        var next1 = sum0;
        var next2 = sum0;
        var next3 = sum0;
        var next4 = sum0;
        var next5 = sum0;
        var next6 = sum0;
        var next7 = sum0;
        var next8 = sum0;
        var next9 = sum0;
        float* p0 = input;
        float* p1 = p0 + step;
        float* p2 = p1 + step;
        float* p3 = p2 + step;
        float* p4 = p3 + step;
        float* p5 = p4 + step;
        float* p6 = p5 + step;
        float* p7 = p6 + step;
        float* p8 = p7 + step;
        float* p9 = p8 + step;
        for (nint i = 0; i < channels; i++, weights += 16, nextWeights += 16)
        {
            var w = Vector512.Load(weights);
            var next = Vector512.Load(nextWeights);
            var v = Vector512.Create(p0[i]);
            sum0 = Avx512F.FusedMultiplyAdd(w, v, sum0);
            next0 = Avx512F.FusedMultiplyAdd(next, v, next0);
            v = Vector512.Create(p1[i]);
            sum1 = Avx512F.FusedMultiplyAdd(w, v, sum1);
            next1 = Avx512F.FusedMultiplyAdd(next, v, next1);
            v = Vector512.Create(p2[i]);
            sum2 = Avx512F.FusedMultiplyAdd(w, v, sum2);
            next2 = Avx512F.FusedMultiplyAdd(next, v, next2);
            v = Vector512.Create(p3[i]);
            sum3 = Avx512F.FusedMultiplyAdd(w, v, sum3);
            next3 = Avx512F.FusedMultiplyAdd(next, v, next3);
            v = Vector512.Create(p4[i]);
            sum4 = Avx512F.FusedMultiplyAdd(w, v, sum4);
            next4 = Avx512F.FusedMultiplyAdd(next, v, next4);
            v = Vector512.Create(p5[i]);
            sum5 = Avx512F.FusedMultiplyAdd(w, v, sum5);
            next5 = Avx512F.FusedMultiplyAdd(next, v, next5);
            v = Vector512.Create(p6[i]);
            sum6 = Avx512F.FusedMultiplyAdd(w, v, sum6);
            next6 = Avx512F.FusedMultiplyAdd(next, v, next6);
            v = Vector512.Create(p7[i]);
            sum7 = Avx512F.FusedMultiplyAdd(w, v, sum7);
            next7 = Avx512F.FusedMultiplyAdd(next, v, next7);
            v = Vector512.Create(p8[i]);
            sum8 = Avx512F.FusedMultiplyAdd(w, v, sum8);
            next8 = Avx512F.FusedMultiplyAdd(next, v, next8);
            v = Vector512.Create(p9[i]);
            sum9 = Avx512F.FusedMultiplyAdd(w, v, sum9);
            next9 = Avx512F.FusedMultiplyAdd(next, v, next9);
        }
        // On the first chunk all ten positions have the same bias. Later
        // chunks add their partial sums to the previous output in place.
        int addStep = bias == null ? stride : 0;
        float* add = bias == null ? output : bias;
        StorePair512(output, add, sum0, next0);
        StorePair512(output + stride, add + addStep, sum1, next1);
        StorePair512(output + 2 * stride, add + 2 * addStep, sum2, next2);
        StorePair512(output + 3 * stride, add + 3 * addStep, sum3, next3);
        StorePair512(output + 4 * stride, add + 4 * addStep, sum4, next4);
        StorePair512(output + 5 * stride, add + 5 * addStep, sum5, next5);
        StorePair512(output + 6 * stride, add + 6 * addStep, sum6, next6);
        StorePair512(output + 7 * stride, add + 7 * addStep, sum7, next7);
        StorePair512(output + 8 * stride, add + 8 * addStep, sum8, next8);
        StorePair512(output + 9 * stride, add + 9 * addStep, sum9, next9);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StorePair512(float* output, float* add, Vector512<float> lo, Vector512<float> hi)
    {
        (lo + Vector512.Load(add)).Store(output);
        (hi + Vector512.Load(add + 16)).Store(output + 16);
    }

    // Adjacent 4x4 tiles overlap by two columns. Carry the right half into
    // the next tile, reading twelve columns per strip instead of twenty.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void TransformInput512(float* source, int row, int pixel, float* patch, int inputs)
    {
        int step = inputs * 6;
        for (int i = 0; i < inputs; i += 16)
        {
            float* p = source + i;
            var aLeft = Vector512.Load(p);
            var aRight = Vector512.Load(p + pixel);
            var bLeft = Vector512.Load(p + row);
            var bRight = Vector512.Load(p + row + pixel);
            var cLeft = Vector512.Load(p + 2 * row);
            var cRight = Vector512.Load(p + 2 * row + pixel);
            var dLeft = Vector512.Load(p + 3 * row);
            var dRight = Vector512.Load(p + 3 * row + pixel);
            for (int t = 0; t < 5; t++)
            {
                p += 2 * pixel;
                ReadRow512(p, pixel, ref aLeft, ref aRight, out var a0, out var a1, out var a2, out var a3);
                ReadRow512(p + row, pixel, ref bLeft, ref bRight, out var b0, out var b1, out var b2, out var b3);
                ReadRow512(p + 2 * row, pixel, ref cLeft, ref cRight, out var c0, out var c1, out var c2, out var c3);
                ReadRow512(p + 3 * row, pixel, ref dLeft, ref dRight, out var d0, out var d1, out var d2, out var d3);
                float* dest = patch + t * inputs + i;
                WriteColumn512(dest, 4 * step, a0, b0, c0, d0);
                WriteColumn512(dest + step, 4 * step, a1, b1, c1, d1);
                WriteColumn512(dest + 2 * step, 4 * step, a2, b2, c2, d2);
                WriteColumn512(dest + 3 * step, 4 * step, a3, b3, c3, d3);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void ReadRow512(float* p, int pixel, ref Vector512<float> left, ref Vector512<float> right,
        out Vector512<float> a, out Vector512<float> b, out Vector512<float> c, out Vector512<float> d)
    {
        var x2 = Vector512.Load(p);
        var x3 = Vector512.Load(p + pixel);
        a = left - x2;
        b = right + x2;
        c = x2 - right;
        d = right - x3;
        left = x2;
        right = x3;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void WriteColumn512(float* output, int stride, Vector512<float> a, Vector512<float> b,
        Vector512<float> c, Vector512<float> d)
    {
        (a - c).Store(output);
        (b + c).Store(output + stride);
        (c - b).Store(output + 2 * stride);
        (b - d).Store(output + 3 * stride);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Reduce512(float* p, out Vector512<float> left, out Vector512<float> right)
    {
        var a = Vector512.Load(p);
        var b = Vector512.Load(p + 96);
        var c = Vector512.Load(p + 192);
        var d = Vector512.Load(p + 288);
        left = a + (b + c);
        right = (b - c) - d;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void TransformOutput512(float* p, float* bias, float* output, int row, int pixel)
    {
        var offset = Vector512.Load(bias);
        for (int t = 0; t < 5; t++, p += 16, output += 2 * pixel)
        {
            Reduce512(p, out var a0, out var a1);
            Reduce512(p + 384, out var b0, out var b1);
            Reduce512(p + 768, out var c0, out var c1);
            Reduce512(p + 1152, out var d0, out var d1);
            ((a0 + (b0 + c0)) + offset).Store(output);
            ((a1 + (b1 + c1)) + offset).Store(output + pixel);
            (((b0 - c0) - d0) + offset).Store(output + row);
            (((b1 - c1) - d1) + offset).Store(output + row + pixel);
        }
    }

    // Broadcast each transformed input once for two independent output panels.
    // Ten accumulators retain the input reduction order for both groups.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void MultiplyPair512(float* patch, float* weights, float* product, int inputs)
    {
        float* nextWeights = weights + 16 * 16 * inputs;
        for (int k = 0; k < 16; k++, patch += inputs * 6, product += 96)
        {
            var sum0 = Vector512<float>.Zero;
            var sum1 = sum0;
            var sum2 = sum0;
            var sum3 = sum0;
            var sum4 = sum0;
            var next0 = sum0;
            var next1 = sum0;
            var next2 = sum0;
            var next3 = sum0;
            var next4 = sum0;
            float* p1 = patch + inputs;
            float* p2 = p1 + inputs;
            float* p3 = p2 + inputs;
            float* p4 = p3 + inputs;
            for (nint i = 0; i < inputs; i++, weights += 16, nextWeights += 16)
            {
                var w = Vector512.Load(weights);
                var next = Vector512.Load(nextWeights);
                var v = Vector512.Create(patch[i]);
                sum0 = Avx512F.FusedMultiplyAdd(w, v, sum0);
                next0 = Avx512F.FusedMultiplyAdd(next, v, next0);
                v = Vector512.Create(p1[i]);
                sum1 = Avx512F.FusedMultiplyAdd(w, v, sum1);
                next1 = Avx512F.FusedMultiplyAdd(next, v, next1);
                v = Vector512.Create(p2[i]);
                sum2 = Avx512F.FusedMultiplyAdd(w, v, sum2);
                next2 = Avx512F.FusedMultiplyAdd(next, v, next2);
                v = Vector512.Create(p3[i]);
                sum3 = Avx512F.FusedMultiplyAdd(w, v, sum3);
                next3 = Avx512F.FusedMultiplyAdd(next, v, next3);
                v = Vector512.Create(p4[i]);
                sum4 = Avx512F.FusedMultiplyAdd(w, v, sum4);
                next4 = Avx512F.FusedMultiplyAdd(next, v, next4);
            }
            sum0.Store(product);
            sum1.Store(product + 16);
            sum2.Store(product + 32);
            sum3.Store(product + 48);
            sum4.Store(product + 64);
            next0.Store(product + ProductElements);
            next1.Store(product + ProductElements + 16);
            next2.Store(product + ProductElements + 32);
            next3.Store(product + ProductElements + 48);
            next4.Store(product + ProductElements + 64);
        }
    }
}
