using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

internal sealed class Pointwise
{
    private readonly int _inputs, _outputs, _width;
    private readonly bool _relu;
    private readonly float[] _weights;

    internal Pointwise(int inputs, int outputs, int width, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias, bool relu)
    {
        if (inputs is not (16 or 24 or 32 or 48 or 64 or 96) || outputs is not (16 or 24 or 32 or 48 or 64 or 96) || width is not (80 or 160))
            throw new ArgumentException("Unexpected pyramid projection.");
        _inputs = inputs;
        _outputs = outputs;
        _width = width;
        _relu = relu;
        _weights = Tile24.Pack(weights, bias.IsEmpty ? new float[outputs] : bias, inputs, outputs);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal unsafe void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {
        int plane = _width * _width;
        if (x.Length != plane * _inputs || y.Length != plane * _outputs || start < 0 || end > _width || start >= end)
            throw new ArgumentException("Invalid pointwise input.");
        float* patch = stackalloc float[24 * _inputs];
        fixed (float* src = x, dst = y, weights = _weights)
        {
            for (int p = start * _width; p < end * _width; p += 24)
            {
                ct.ThrowIfCancellationRequested();
                int pixel = Math.Min(p, end * _width - 24);
                if (pixel >= (start + 1) * _width && GatedProjection.Same(src + pixel, _width, _inputs, plane))
                {
                    for (int c = 0; c < _outputs; c++)
                    {
                        float* q = dst + c * plane + pixel;
                        Avx.Store(q, Avx.LoadVector256(q - _width));
                        Avx.Store(q + 8, Avx.LoadVector256(q + 8 - _width));
                        Avx.Store(q + 16, Avx.LoadVector256(q + 16 - _width));
                    }
                    continue;
                }
                for (int c = 0; c < _inputs; c++)
                {
                    float* q = src + c * plane + pixel;
                    float* t = patch + c * 24;
                    Avx.Store(t, Avx.LoadVector256(q));
                    Avx.Store(t + 8, Avx.LoadVector256(q + 8));
                    Avx.Store(t + 16, Avx.LoadVector256(q + 16));
                }
                Tile24.Project(patch, weights, dst + pixel, _inputs, _outputs, plane, _relu);
            }
        }
    }
}
