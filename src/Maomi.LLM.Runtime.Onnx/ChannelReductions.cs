using System.Numerics;
using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    // The physical channel axis is contiguous. Reuse the per-channel factors
    // across pixels and keep the original (x - mean) * factor + bias order.
    private static void NormalizeChannels(ReadOnlySpan<float> x, ReadOnlySpan<float> scale,
        ReadOnlySpan<float> bias, ReadOnlySpan<float> mean, ReadOnlySpan<float> variance,
        Span<float> y, float epsilon, CancellationToken ct)
    {
        Span<float> factors = stackalloc float[scale.Length];
        for (int c = 0; c < scale.Length; c++)
            factors[c] = scale[c] / MathF.Sqrt(variance[c] + epsilon);
        var f = MemoryMarshal.Cast<float, Vector<float>>(factors);
        var b = MemoryMarshal.Cast<float, Vector<float>>(bias);
        var m = MemoryMarshal.Cast<float, Vector<float>>(mean);
        var src = MemoryMarshal.Cast<float, Vector<float>>(x);
        var dst = MemoryMarshal.Cast<float, Vector<float>>(y);
        for (int i = 0; i < src.Length; i += f.Length)
        {
            if ((i & 127) == 0) ct.ThrowIfCancellationRequested();
            for (int j = 0; j < f.Length; j++)
                dst[i + j] = (src[i + j] - m[j]) * f[j] + b[j];
        }
    }

    // Independent channel lanes preserve pixel order and accumulation precision.
    private static void MeanChannels(ReadOnlySpan<float> a, Span<float> y, bool single, CancellationToken ct)
    {
        int channels = y.Length, pixels = a.Length / channels;
        int ch = 0;
        for (; ch <= channels - Vector<float>.Count; ch += Vector<float>.Count)
        {
            if (single)
            {
                var sum = Vector<float>.Zero;
                for (int p = 0; p < pixels; p++)
                {
                    if ((p & 1023) == 0) ct.ThrowIfCancellationRequested();
                    sum += new Vector<float>(a[(p * channels + ch)..]);
                }
                (sum / pixels).CopyTo(y[ch..]);
            }
            else
            {
                var lo = Vector<double>.Zero;
                var hi = Vector<double>.Zero;
                for (int p = 0; p < pixels; p++)
                {
                    if ((p & 1023) == 0) ct.ThrowIfCancellationRequested();
                    Vector.Widen(new Vector<float>(a[(p * channels + ch)..]), out var left, out var right);
                    lo += left;
                    hi += right;
                }
                Vector.Narrow(lo / pixels, hi / pixels).CopyTo(y[ch..]);
            }
        }
        for (; ch < channels; ch++)
        {
            double sum = 0;
            float sum32 = 0;
            for (int p = 0; p < pixels; p++)
            {
                if ((p & 1023) == 0) ct.ThrowIfCancellationRequested();
                float value = a[p * channels + ch];
                if (single) sum32 += value;
                else sum += value;
            }
            y[ch] = single ? sum32 / pixels : (float)(sum / pixels);
        }
    }

    // Common final 3x2 pooling window. Write planar output as part of the reduction.
    private static void Pool3x2(ReadOnlySpan<float> x, int channels, int width, Span<float> y, CancellationToken ct)
    {
        int stride = width * channels;
        for (int col = 0; col < width / 2; col++)
        {
            ct.ThrowIfCancellationRequested();
            int first = 2 * col * channels;
            for (int k = 0; k < channels; k++)
            {
                if ((k & 2047) == 0) ct.ThrowIfCancellationRequested();
                int j = first + k;
                double sum = (double)x[j] + x[j + channels] + x[j + stride] + x[j + stride + channels]
                    + x[j + 2 * stride] + x[j + 2 * stride + channels];
                y[k * (width / 2) + col] = (float)(sum / 6);
            }
        }
    }
}
