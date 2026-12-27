using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

/// <summary>
/// PP-OCRv6 Tiny FP32: two dense 1×1 NCHW convolutions with the exported
/// Div → Erf → Add → Mul → Mul gate between them. The weights are immutable.
/// </summary>
internal sealed class GatedProjection
{
    private const int Tile = 24;
    private readonly int _inputs, _hidden, _outputs, _plane;
    private readonly float[] _first, _second;
    private readonly float _divisor, _shift, _scale;

    internal GatedProjection(int inputChannels, int hiddenChannels, int outputChannels, int plane,
        ReadOnlySpan<float> w1, ReadOnlySpan<float> b1, ReadOnlySpan<float> w2, ReadOnlySpan<float> b2,
        float divisor, float shift, float scale)
    {
        if (!Avx2.IsSupported || !Fma.IsSupported)
            throw new PlatformNotSupportedException("The Tiny FP32 gated pair requires AVX2 and FMA.");
        // Bound stack buffers to 54 KiB for Small, 45 KiB for Tiny.
        if (inputChannels is < 1 or > 192 || hiddenChannels is < 4 or > 384 ||
            outputChannels is < 4 or > 192 || (hiddenChannels | outputChannels) % 4 != 0 ||
            plane < 1 || plane > int.MaxValue / Math.Max(inputChannels, outputChannels))
            throw new ArgumentException("Invalid Tiny gated projection dimensions.");
        if (divisor == 0 || !float.IsFinite(divisor) || !float.IsFinite(shift) || !float.IsFinite(scale))
            throw new ArgumentException("Invalid Tiny gate constants.");

        _inputs = inputChannels;
        _hidden = hiddenChannels;
        _outputs = outputChannels;
        _plane = plane;
        _divisor = divisor;
        _shift = shift;
        _scale = scale;
        _first = Tile24.Pack(w1, b1, inputChannels, hiddenChannels);
        _second = Tile24.Pack(w2, b2, hiddenChannels, outputChannels);
    }

    // Only compare within a worker's completed stripe. The source and destination
    // must be disjoint, and the entire 24-pixel vector must match in every plane.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static unsafe bool Same(float* p, int width, int channels, int plane)
    {
        for (int c = 0; c < channels; c++, p += plane)
        {
            var diff = Avx.LoadVector256(p) ^ Avx.LoadVector256(p - width);
            diff |= Avx.LoadVector256(p + 8) ^ Avx.LoadVector256(p + 8 - width);
            diff |= Avx.LoadVector256(p + 16) ^ Avx.LoadVector256(p + 16 - width);
            if (!Avx.TestZ(diff.AsInt32(), diff.AsInt32())) return false;
        }
        return true;
    }

    internal void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct) =>
        Compute(x, y, start, end, false, ct);

    internal void RunResidual(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {
        if (_inputs != _outputs) throw new InvalidOperationException("Residual channels must match.");
        Compute(x, y, start, end, true, ct);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void Compute(ReadOnlySpan<float> x, Span<float> y, int start, int end, bool residual, CancellationToken ct)
    {
        if (x.Length != _inputs * _plane || y.Length != _outputs * _plane ||
            x.Overlaps(y))
            throw new ArgumentException("Expected disjoint projection buffers.");
        ct.ThrowIfCancellationRequested();

        // Each tile reads all input channels before its first write to the destination.
        // For a short final tile we reuse the input staging area for the padded output.
        float* patch = stackalloc float[Tile * Math.Max(_inputs, _outputs)];
        float* hidden = stackalloc float[Tile * _hidden];
        fixed (float* src = x, dst = y, first = _first, second = _second)
        {
            if (start < 0 || end < start || end > (_plane + Tile - 1) / Tile)
                throw new ArgumentOutOfRangeException(nameof(start));
            int pixel = start * Tile;
            int stop = Math.Min(end * Tile, _plane);
            for (; pixel <= stop - Tile; pixel += Tile)
            {
                ct.ThrowIfCancellationRequested();
                int width = _plane == 25600 ? 160 : 80;
                if (_plane >= 6400 && pixel >= start * Tile + width &&
                    Same(src + pixel, width, _inputs, _plane))
                {
                    for (int c = 0; c < _outputs; c++)
                    {
                        float* outRow = dst + c * _plane + pixel;
                        Avx.Store(outRow, Avx.LoadVector256(outRow - width));
                        Avx.Store(outRow + 8, Avx.LoadVector256(outRow - width + 8));
                        Avx.Store(outRow + 16, Avx.LoadVector256(outRow - width + 16));
                    }
                    continue;
                }
                for (int c = 0; c < _inputs; c++)
                {
                    float* p = src + c * _plane + pixel;
                    float* t = patch + c * Tile;
                    Avx.Store(t, Avx.LoadVector256(p));
                    Avx.Store(t + 8, Avx.LoadVector256(p + 8));
                    Avx.Store(t + 16, Avx.LoadVector256(p + 16));
                }
                Tile24.Project(patch, first, hidden, _inputs, _hidden, Tile);
                Gate(hidden);
                Tile24.Project(hidden, second, dst + pixel, _hidden, _outputs, _plane, skip: residual ? patch : null);
            }

            int tail = stop - pixel;
            if (tail != 0)
            {
                ct.ThrowIfCancellationRequested();
                // A tail may not read from the next worker or write beyond the plane.
                // Zero-fill only the inactive lanes and never write them to y.
                for (int c = 0; c < _inputs; c++)
                {
                    var row = new Span<float>(patch + c * Tile, Tile);
                    x.Slice(c * _plane + pixel, tail).CopyTo(row);
                    row[tail..].Clear();
                }
                Tile24.Project(patch, first, hidden, _inputs, _hidden, Tile);
                Gate(hidden);
                // The tail writes back to patch. Each group consumes all its
                // residual values before any store to those four channels.
                Tile24.Project(hidden, second, patch, _hidden, _outputs, Tile, skip: residual ? patch : null);
                for (int c = 0; c < _outputs; c++)
                    new ReadOnlySpan<float>(patch + c * Tile, tail).CopyTo(y[(c * _plane + pixel)..]);
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void Gate(float* hidden)
    {
        var div = Vector256.Create(_divisor);
        var shift = Vector256.Create(_shift);
        var scale = Vector256.Create(_scale);
        float* end = hidden + Tile * _hidden;
        for (float* p = hidden; p < end; p += 8)
        {
            var x = Avx.LoadVector256(p);
            // Preserve both divisions and the rounded product before the final scale.
            var value = x * (Erf(x / div) + shift);
            Avx.Store(p, value * scale);
        }
    }

    // Match the FP32 FMA gate in CpuKernelDispatch.Tensors, including its
    // saturation at |x| >= 4. Apply the sign explicitly for .NET 8 as well.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Erf(Vector256<float> v)
    {
        var z = Vector256.Abs(v);
        var t = z * z;
        var q = Fma.MultiplyAdd(Vector256.Create(2.68050758e-7f), t, Vector256.Create(7.36081706e-5f));
        var p = Fma.MultiplyAdd(Vector256.Create(6.93482437e-6f), t, Vector256.Create(.000414636396f));
        q = Fma.MultiplyAdd(q, t, Vector256.Create(.00142406079f));
        p = Fma.MultiplyAdd(p, t, Vector256.Create(.00421962427f));
        q = Fma.MultiplyAdd(q, t, Vector256.Create(.0162932342f));
        p = Fma.MultiplyAdd(p, t, Vector256.Create(.0557753435f));
        q = Fma.MultiplyAdd(q, t, Vector256.Create(.11739378f));
        p = Fma.MultiplyAdd(p, t, Vector256.Create(.192459173f));
        q = Fma.MultiplyAdd(q, t, Vector256.Create(.503896097f));
        p = Fma.MultiplyAdd(p, t, Vector256.Create(1.12837919f));
        q = Fma.MultiplyAdd(q, t, Vector256<float>.One);
        var magnitude = Avx.Min(Vector256<float>.One, z * p / q);
        var clipped = Vector256.ConditionalSelect(Vector256.GreaterThanOrEqual(z, Vector256.Create(4f)),
            Vector256<float>.One, magnitude);
        return Vector256.Abs(clipped) | (v & Vector256.Create(-0.0f));
    }
}
