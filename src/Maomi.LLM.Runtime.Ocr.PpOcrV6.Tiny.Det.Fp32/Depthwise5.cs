using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

// The two high-resolution pyramid branches have separate 5x5 filters for
// each of their 64 channels. A zero halo covers the 2-pixel edge on all sides.
internal sealed class Depthwise5
{
    private readonly float[] _weights, _bias;
    private readonly int _width;

    internal Depthwise5(int width, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias)
    {
        if (width is not (80 or 160) || weights.Length != 64 * 25 || bias.Length != 64)
            throw new ArgumentException("Invalid pyramid depthwise convolution.");
        _width = width;
        _weights = weights.ToArray();
        _bias = bias.ToArray();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal unsafe void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {
        int width = _width, plane = width * width, pitch = width + 4;
        if (x.Length != 64 * plane || y.Length != x.Length || start < 0 || end > 64 || end <= start)
            throw new ArgumentException("Invalid depthwise plane range.");
        // Stage one plane at a time. Use a rotating window of five rows.
        float* buffer = stackalloc float[5 * pitch];
        new Span<float>(buffer, 5 * pitch).Clear();
        fixed (float* weights = _weights, dst = y)
        {
            for (int channel = start; channel < end; channel++)
            {
                var bias = Vector256.Create(_bias[channel]);
                float* kernel = weights + channel * 25;
                float* a = buffer;
                float* b = a + pitch;
                float* c = b + pitch;
                float* d = c + pitch;
                float* e = d + pitch;
                new Span<float>(a, pitch * 2).Clear();
                x.Slice(channel * plane, width).CopyTo(new Span<float>(c + 2, width));
                x.Slice(channel * plane + width, width).CopyTo(new Span<float>(d + 2, width));
                int identical = 0;
                for (int r = 0; r < width; r++)
                {
                    ct.ThrowIfCancellationRequested();
                    var bottom = new Span<float>(e + 2, width);
                    if (r < width - 2) x.Slice(channel * plane + (r + 2) * width, width).CopyTo(bottom);
                    else bottom.Clear();
                    if (r < width - 2 && MemoryMarshal.Cast<float, int>(bottom)
                        .SequenceEqual(new ReadOnlySpan<int>(d + 2, width)))
                        identical++;
                    else
                        identical = 0;
                    if (identical >= 5)
                    {
                        int pos = channel * plane + r * width;
                        y.Slice(pos - width, width).CopyTo(y[pos..]);
                    }
                    int columns = identical >= 5 ? 0 : width;
                    // Both pyramid widths are multiples of 80. Ten independent
                    // vectors share each broadcast and preserve the 25-tap order.
                    for (int col = 0; col < columns; col += 80)
                    {
                        var t0 = bias; var t1 = bias; var t2 = bias; var t3 = bias; var t4 = bias;
                        var t5 = bias; var t6 = bias; var t7 = bias; var t8 = bias; var t9 = bias;
                        Row(a + col, kernel, ref t0, ref t1, ref t2, ref t3, ref t4, ref t5, ref t6, ref t7, ref t8, ref t9);
                        Row(b + col, kernel + 5, ref t0, ref t1, ref t2, ref t3, ref t4, ref t5, ref t6, ref t7, ref t8, ref t9);
                        Row(c + col, kernel + 10, ref t0, ref t1, ref t2, ref t3, ref t4, ref t5, ref t6, ref t7, ref t8, ref t9);
                        Row(d + col, kernel + 15, ref t0, ref t1, ref t2, ref t3, ref t4, ref t5, ref t6, ref t7, ref t8, ref t9);
                        Row(e + col, kernel + 20, ref t0, ref t1, ref t2, ref t3, ref t4, ref t5, ref t6, ref t7, ref t8, ref t9);
                        float* target = dst + channel * plane + r * width + col;
                        Avx.Store(target, t0); Avx.Store(target + 8, t1);
                        Avx.Store(target + 16, t2); Avx.Store(target + 24, t3);
                        Avx.Store(target + 32, t4); Avx.Store(target + 40, t5);
                        Avx.Store(target + 48, t6); Avx.Store(target + 56, t7);
                        Avx.Store(target + 64, t8); Avx.Store(target + 72, t9);
                    }
                    float* temp = a; a = b; b = c; c = d; d = e; e = temp;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Row(float* p, float* w,
        ref Vector256<float> t0, ref Vector256<float> t1, ref Vector256<float> t2, ref Vector256<float> t3, ref Vector256<float> t4,
        ref Vector256<float> t5, ref Vector256<float> t6, ref Vector256<float> t7, ref Vector256<float> t8, ref Vector256<float> t9)
    {
        for (int i = 0; i < 5; i++)
        {
            var weight = Avx.BroadcastScalarToVector256(w + i);
            t0 = Fma.MultiplyAdd(Avx.LoadVector256(p + i), weight, t0);
            t1 = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 8), weight, t1);
            t2 = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 16), weight, t2);
            t3 = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 24), weight, t3);
            t4 = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 32), weight, t4);
            t5 = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 40), weight, t5);
            t6 = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 48), weight, t6);
            t7 = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 56), weight, t7);
            t8 = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 64), weight, t8);
            t9 = Fma.MultiplyAdd(Avx.LoadVector256(p + i + 72), weight, t9);
        }
    }
}
