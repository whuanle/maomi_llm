using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed partial class YoloV8Convolution
{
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
            for (int i = 0; i < inner; i++, weights += 16)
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

    // One transform coordinate covers six Winograd tiles. Input expands by
    // six rows and weights by sixteen lanes per channel on each iteration.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Multiply512(float* patch, float* weights, float* product, int inputs)
    {
        for (int k = 0; k < 16; k++, patch += inputs * 6, product += 96)
        {
            var sum0 = Vector512<float>.Zero;
            var sum1 = sum0;
            var sum2 = sum0;
            var sum3 = sum0;
            var sum4 = sum0;
            var sum5 = sum0;
            float* p1 = patch + inputs;
            float* p2 = p1 + inputs;
            float* p3 = p2 + inputs;
            float* p4 = p3 + inputs;
            float* p5 = p4 + inputs;
            for (int i = 0; i < inputs; i++, weights += 16)
            {
                var w = Vector512.Load(weights);
                sum0 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(patch[i]), sum0);
                sum1 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p1[i]), sum1);
                sum2 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p2[i]), sum2);
                sum3 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p3[i]), sum3);
                sum4 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p4[i]), sum4);
                sum5 = Avx512F.FusedMultiplyAdd(w, Vector512.Create(p5[i]), sum5);
            }
            sum0.Store(product);
            sum1.Store(product + 16);
            sum2.Store(product + 32);
            sum3.Store(product + 48);
            sum4.Store(product + 64);
            sum5.Store(product + 80);
        }
    }
}
