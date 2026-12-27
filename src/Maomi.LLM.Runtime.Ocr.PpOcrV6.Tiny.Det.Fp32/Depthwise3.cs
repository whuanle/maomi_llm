using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

// Stride-one backbone filters. All three resolutions fit whole 40-pixel blocks.
internal static class Depthwise3
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static unsafe void Run(ReadOnlySpan<float> x, Span<float> y, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> bias, int width, int start, int end, CancellationToken ct)
    {
        int plane = width * width;
        if (width is not (40 or 80 or 160) || weights.Length != 9 * bias.Length ||
            x.Length != bias.Length * plane || x.Length != y.Length || start < 0 || start >= end || end > bias.Length)
            throw new ArgumentException("Invalid detector depthwise range.");

        int pitch = width + 2;
        float* rows = stackalloc float[3 * pitch];
        new Span<float>(rows, 3 * pitch).Clear();
        fixed (float* filters = weights, dst = y)
        {
            for (int channel = start; channel < end; channel++)
            {
                float* kernel = filters + channel * 9;
                var initial = Vector256.Create(bias[channel]);
                float* top = rows;
                float* mid = top + pitch;
                float* low = mid + pitch;
                new Span<float>(top + 1, width).Clear();
                int offset = channel * plane;
                x.Slice(offset, width).CopyTo(new Span<float>(mid + 1, width));
                for (int row = 0; row < width; row++, offset += width)
                {
                    ct.ThrowIfCancellationRequested();
                    var bottom = new Span<float>(low + 1, width);
                    if (row + 1 < width) x.Slice(offset + width, width).CopyTo(bottom);
                    else bottom.Clear();
                    for (int col = 0; col < width; col += 40)
                    {
                        var a = initial; var b = initial; var c = initial; var d = initial; var e = initial;
                        Row(top + col, kernel, ref a, ref b, ref c, ref d, ref e);
                        Row(mid + col, kernel + 3, ref a, ref b, ref c, ref d, ref e);
                        Row(low + col, kernel + 6, ref a, ref b, ref c, ref d, ref e);
                        float* target = dst + offset + col;
                        Avx.Store(target, a);
                        Avx.Store(target + 8, b);
                        Avx.Store(target + 16, c);
                        Avx.Store(target + 24, d);
                        Avx.Store(target + 32, e);
                    }
                    float* temp = top;
                    top = mid;
                    mid = low;
                    low = temp;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Row(float* p, float* w, ref Vector256<float> a, ref Vector256<float> b,
        ref Vector256<float> c, ref Vector256<float> d, ref Vector256<float> e)
    {
        for (int i = 0; i < 3; i++)
        {
            var weight = Avx.BroadcastScalarToVector256(w + i);
            a = Fma.MultiplyAdd(Avx.LoadVector256(p + i), weight, a);
            b = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 8), weight, b);
            c = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 16), weight, c);
            d = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 24), weight, d);
            e = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 32), weight, e);
        }
    }
}
