using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed partial class YoloV8Convolution
{
    // Process half the 16-channel panel per pass. Twelve accumulators leave
    // room for both weight vectors, one broadcast and a temporary product.
    // The initial addend is absent in Winograd, shared across pixels for bias,
    // or points at six independent partial sums for a segmented direct dot.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Tile128(float* input, int step, int row, int pixel, int channels,
        float* panel, float* addend, int addendStride, float* output, int stride, int kernel)
    {
        int columns = pixel == channels ? 1 : kernel;
        int inner = pixel == channels ? kernel * channels : channels;
        for (int offset = 0; offset < 16; offset += 8)
        {
            float* weights = panel + offset;
            var a0 = Vector128<float>.Zero;
            var a1 = a0;
            var b0 = a0;
            var b1 = a0;
            var c0 = a0;
            var c1 = a0;
            var d0 = a0;
            var d1 = a0;
            var e0 = a0;
            var e1 = a0;
            var f0 = a0;
            var f1 = a0;
            for (int y = 0; y < kernel; y++)
            for (int x = 0; x < columns; x++)
            {
                float* a = input + y * row + x * pixel;
                float* b = a + step;
                float* c = b + step;
                float* d = c + step;
                float* e = d + step;
                float* f = e + step;
                for (int i = 0; i < inner; i++, weights += 16)
                {
                    var lo = Vector128.Load(weights);
                    var hi = Vector128.Load(weights + 4);
                    var v = Vector128.Create(a[i]);
                    a0 += lo * v;
                    a1 += hi * v;
                    v = Vector128.Create(b[i]);
                    b0 += lo * v;
                    b1 += hi * v;
                    v = Vector128.Create(c[i]);
                    c0 += lo * v;
                    c1 += hi * v;
                    v = Vector128.Create(d[i]);
                    d0 += lo * v;
                    d1 += hi * v;
                    v = Vector128.Create(e[i]);
                    e0 += lo * v;
                    e1 += hi * v;
                    v = Vector128.Create(f[i]);
                    f0 += lo * v;
                    f1 += hi * v;
                }
            }

            if (addend != null)
            {
                float* p = addend + offset;
                a0 += Vector128.Load(p);
                a1 += Vector128.Load(p + 4);
                b0 += Vector128.Load(p + addendStride);
                b1 += Vector128.Load(p + addendStride + 4);
                c0 += Vector128.Load(p + 2 * addendStride);
                c1 += Vector128.Load(p + 2 * addendStride + 4);
                p += 3 * addendStride;
                d0 += Vector128.Load(p);
                d1 += Vector128.Load(p + 4);
                e0 += Vector128.Load(p + addendStride);
                e1 += Vector128.Load(p + addendStride + 4);
                f0 += Vector128.Load(p + 2 * addendStride);
                f1 += Vector128.Load(p + 2 * addendStride + 4);
            }
            float* dest = output + offset;
            a0.Store(dest);
            a1.Store(dest + 4);
            b0.Store(dest + stride);
            b1.Store(dest + stride + 4);
            c0.Store(dest + 2 * stride);
            c1.Store(dest + 2 * stride + 4);
            dest += 3 * stride;
            d0.Store(dest);
            d1.Store(dest + 4);
            e0.Store(dest + stride);
            e1.Store(dest + stride + 4);
            f0.Store(dest + 2 * stride);
            f1.Store(dest + 2 * stride + 4);
        }
    }

    private static unsafe void Activate128(float* output, float* skip, int width, int stride, int channels)
    {
        for (int i = 0; i < width; i++, output += stride)
        {
            for (int c = 0; c < channels; c += 4)
            {
                var x = Vector128.Load(output + c);
                var activated = x * (Vector128<float>.One / (Vector128<float>.One + Exp128(-x)));
                if (skip != null) activated += Vector128.Load(skip + c);
                activated.Store(output + c);
            }
            if (skip != null) skip += stride;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector128<float> Exp128(Vector128<float> x)
    {
        if (Vector128.GreaterThanAny(Vector128.Abs(x), Vector128.Create(87f)))
            return ExpSlow128(x);
        // Use the integer conversion for rounding on baseline SSE2. The split
        // ln(2) keeps the first range reduction exact without a fused operation.
        var exponent = Sse2.ConvertToVector128Int32(x * Vector128.Create(1.4426950408889634f));
        var n = Sse2.ConvertToVector128Single(exponent);
        var r = x - n * Vector128.Create(0.693145751953125f);
        r -= n * Vector128.Create(1.428606765330187e-6f);
        var p = r * Vector128.Create(1f / 5040) + Vector128.Create(1f / 720);
        p = r * p + Vector128.Create(1f / 120);
        p = r * p + Vector128.Create(1f / 24);
        p = r * p + Vector128.Create(1f / 6);
        p = r * p + Vector128.Create(0.5f);
        p = r * p + Vector128<float>.One;
        p = r * p + Vector128<float>.One;
        return p * Sse2.ShiftLeftLogical(exponent + Vector128.Create(127), 23).AsSingle();
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static Vector128<float> ExpSlow128(Vector128<float> x) =>
        Vector128.Create(MathF.Exp(x[0]), MathF.Exp(x[1]), MathF.Exp(x[2]), MathF.Exp(x[3]));
}
