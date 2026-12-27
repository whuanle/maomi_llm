using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

// Node 234 only. Nearest-neighbor pyramid planes are concatenated in
// 8x, 4x, 2x, 1x order. Each scale contributes 16 or 24 channels to a 3x3 Conv.
internal sealed class Sliding
{
    private const int Side = 160, Plane = Side * Side;
    private const int EdgePitch = 28, PrefixWidth = (Side / 4) * 3;
    private readonly float[] _weights;

    private readonly int _channels;

    internal Sliding(ReadOnlySpan<float> weights, ReadOnlySpan<float> bias)
    {
        if (bias.Length is not (16 or 24)) throw new ArgumentException("Invalid pyramid head width.");
        _channels = bias.Length;
        _weights = Tile24.Pack(weights, bias, 36 * _channels, _channels);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal unsafe void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {
        if (x.Length != 4 * _channels * Plane || y.Length != _channels * Plane || start < 0 || start >= end || end > Side)
            throw new ArgumentException("Invalid detector head.");

        // Up to 50.25 KiB of stripe-local buffers, including two independently
        // initialized prefixes. Neither prefix may cross a worker boundary.
        int size = EdgePitch * 2 * _channels;
        float* rows = stackalloc float[3 * size];
        float* patch = stackalloc float[2 * _channels * 32];
        float* tile = stackalloc float[_channels * 24];
        float* first = stackalloc float[_channels * PrefixWidth];
        float* second = stackalloc float[_channels * Side];
        fixed (float* src = x, dst = y, weights = _weights)
        {
            float* a = rows;
            float* b = a + size;
            float* c = b + size;
            for (int r = start; r < end; r++)
            {
                ct.ThrowIfCancellationRequested();
                if (r == start || (r & 7) is not (>= 2 and <= 6))
                {
                    // The final eight-cell tile starts at 12. The four
                    // repeated cells have identical neighbors and FMA order.
                    for (int i = 0; i < 20; i += 8)
                    {
                        int cell = Math.Min(i, 12);
                        Prefix(patch, src, r, cell, 8, weights, null, tile, 0);
                        for (int o = 0; o < _channels; o++)
                            DoubleCells(tile + 24 * o, first + o * PrefixWidth + cell * 6);
                    }
                }
                if (r == start || (r & 3) != 2)
                {
                    for (int cell = 0; cell < 40; cell += 8)
                    {
                        Prefix(patch, src + _channels * Plane, r, cell, 4, weights, first + cell * 3, tile, _channels);
                        for (int o = 0; o < _channels; o++)
                            Expand(tile + 24 * o, second + o * Side + cell * 4);
                    }
                }
                // The 2x and 1x planes need every pixel. Read NCHW in
                // place except at image boundaries, where we zero-pad.
                for (int col = 0; col < Side; col += 24)
                {
                    int left = Math.Min(col, Side - 24);
                    if (left > 0 && left + 24 < Side && r > 0 && r + 1 < Side)
                    {
                        float* line = src + 2 * _channels * Plane + r * Side + left - 1;
                        Project(line - Side, line, line + Side, weights, second + left, dst + r * Side + left, 2 * _channels, 4 * _channels, Plane);
                        continue;
                    }
                    Pack(a, src, r - 1, left);
                    Pack(b, src, r, left);
                    Pack(c, src, r + 1, left);
                    Project(a, b, c, weights, second + left, dst + r * Side + left, 2 * _channels, 4 * _channels, EdgePitch);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void Pack(float* dst, float* src, int row, int left)
    {
        if ((uint)row >= Side) { new Span<float>(dst, 2 * _channels * EdgePitch).Clear(); return; }
        for (int i = 2 * _channels; i < 4 * _channels; i++, dst += EdgePitch)
        {
            float* p = src + i * Plane + row * Side + left;
            dst[0] = left == 0 ? 0 : p[-1];
            Avx.Store(dst + 1, Avx.LoadVector256(p));
            Avx.Store(dst + 9, Avx.LoadVector256(p + 8));
            Avx.Store(dst + 17, Avx.LoadVector256(p + 16));
            dst[25] = left + 24 == Side ? 0 : p[24];
        }
    }

    // A nearest-neighbor run of length >= 3 can be shortened to three
    // identical samples. The left, interior and right 3-tap windows are
    // unchanged. Eight runs now fit into one 24-pixel convolution.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void Prefix(float* patch, float* src, int row, int cell, int scale,
        float* weights, float* previous, float* tile, int start)
    {
        float* extra = patch + _channels * 32;
        float* a = patch;
        float* c = patch;
        Compact(patch, src, row, cell, scale);
        if (row % scale == 0)
        {
            Compact(extra, src, row - 1, cell, scale);
            a = extra;
        }
        else if (row % scale == scale - 1)
        {
            Compact(extra, src, row + 1, cell, scale);
            c = extra;
        }
        Project(a, patch, c, weights, previous, tile, start, start + _channels, 32);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void Compact(float* dst, float* src, int row, int cell, int scale)
    {
        if ((uint)row >= Side) { new Span<float>(dst, _channels * 32).Clear(); return; }
        int left = cell * scale;
        for (int i = 0; i < _channels; i++, dst += 32)
        {
            float* p = src + i * Plane + row * Side + left;
            var v = Vector256.Create(p[0], p[scale], p[2 * scale], p[3 * scale], p[4 * scale],
                p[5 * scale], p[6 * scale], p[7 * scale]);
            dst[0] = left == 0 ? 0 : p[-1];
            Avx.Store(dst + 1, Avx2.PermuteVar8x32(v, Vector256.Create(0, 0, 0, 1, 1, 1, 2, 2)));
            Avx.Store(dst + 9, Avx2.PermuteVar8x32(v, Vector256.Create(2, 3, 3, 3, 4, 4, 4, 5)));
            Avx.Store(dst + 17, Avx2.PermuteVar8x32(v, Vector256.Create(5, 5, 6, 6, 6, 7, 7, 7)));
            dst[25] = left + 8 * scale == Side ? 0 : p[8 * scale];
        }
    }

    // Each [left, middle, right] in the 8x grid initializes two 4x cells.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void DoubleCells(float* p, float* dst)
    {
        for (int i = 0; i < 2; i++, p += 12, dst += 24)
        {
            var a = Avx.LoadVector256(p);
            var b = Avx.LoadVector256(p + 4);
            Avx.Store(dst, Avx2.PermuteVar8x32(a, Vector256.Create(0, 1, 1, 1, 1, 2, 3, 4)));
            Avx.Store(dst + 8, Avx2.PermuteVar8x32(a, Vector256.Create(4, 4, 4, 5, 6, 7, 7, 7)));
            Avx.Store(dst + 16, Avx2.PermuteVar8x32(b, Vector256.Create(3, 4, 5, 6, 6, 6, 6, 7)));
        }
    }

    // Restore [left, middle, middle, right] before the last two groups.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Expand(float* p, float* dst)
    {
        for (int i = 0; i < 2; i++, p += 12, dst += 16)
        {
            Avx.Store(dst, Avx2.PermuteVar8x32(Avx.LoadVector256(p), Vector256.Create(0, 1, 1, 2, 3, 4, 4, 5)));
            Avx.Store(dst + 8, Avx2.PermuteVar8x32(Avx.LoadVector256(p + 4), Vector256.Create(2, 3, 3, 4, 5, 6, 6, 7)));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private unsafe void Project(float* top, float* mid, float* low, float* weights,
        float* previous, float* dst, int start, int end, int pitch)
    {
        // 12 accumulators, three pixel vectors and one broadcast fit in 16 YMM registers.
        // Channels are traversed in the original order, starting with the bias.
        int stride = end == 4 * _channels ? Plane : 24;
        for (int o = 0; o < _channels; o += 4)
        {
            float* w = weights + o * (1 + 36 * _channels);
            Vector256<float> a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3;
            if (previous == null)
            {
                a0 = b0 = c0 = Avx.BroadcastScalarToVector256(w);
                a1 = b1 = c1 = Avx.BroadcastScalarToVector256(w + 1);
                a2 = b2 = c2 = Avx.BroadcastScalarToVector256(w + 2);
                a3 = b3 = c3 = Avx.BroadcastScalarToVector256(w + 3);
            }
            else
            {
                int prior = start == _channels ? PrefixWidth : Side;
                float* q = previous + o * prior;
                a0 = Avx.LoadVector256(q);
                b0 = Avx.LoadVector256(q + 8);
                c0 = Avx.LoadVector256(q + 16);
                a1 = Avx.LoadVector256(q + prior);
                b1 = Avx.LoadVector256(q + prior + 8);
                c1 = Avx.LoadVector256(q + prior + 16);
                a2 = Avx.LoadVector256(q + 2 * prior);
                b2 = Avx.LoadVector256(q + 2 * prior + 8);
                c2 = Avx.LoadVector256(q + 2 * prior + 16);
                a3 = Avx.LoadVector256(q + 3 * prior);
                b3 = Avx.LoadVector256(q + 3 * prior + 8);
                c3 = Avx.LoadVector256(q + 3 * prior + 16);
            }
            w += 4 + start * 36;
            for (int offset = 0; offset < (end - start) * pitch; offset += pitch)
            {
                for (int ky = 0; ky < 3; ky++, w += 12)
                {
                    float* p = (ky == 0 ? top : ky == 1 ? mid : low) + offset;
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
                    {
                        var a = Avx.LoadVector256(p + 1);
                        var b = Avx.LoadVector256(p + 9);
                        var c = Avx.LoadVector256(p + 17);
                        var weight = Avx.BroadcastScalarToVector256(w + 4);
                        a0 = Fma.MultiplyAdd(a, weight, a0);
                        b0 = Fma.MultiplyAdd(b, weight, b0);
                        c0 = Fma.MultiplyAdd(c, weight, c0);
                        weight = Avx.BroadcastScalarToVector256(w + 5);
                        a1 = Fma.MultiplyAdd(a, weight, a1);
                        b1 = Fma.MultiplyAdd(b, weight, b1);
                        c1 = Fma.MultiplyAdd(c, weight, c1);
                        weight = Avx.BroadcastScalarToVector256(w + 6);
                        a2 = Fma.MultiplyAdd(a, weight, a2);
                        b2 = Fma.MultiplyAdd(b, weight, b2);
                        c2 = Fma.MultiplyAdd(c, weight, c2);
                        weight = Avx.BroadcastScalarToVector256(w + 7);
                        a3 = Fma.MultiplyAdd(a, weight, a3);
                        b3 = Fma.MultiplyAdd(b, weight, b3);
                        c3 = Fma.MultiplyAdd(c, weight, c3);
                    }
                    {
                        var a = Avx.LoadVector256(p + 2);
                        var b = Avx.LoadVector256(p + 10);
                        var c = Avx.LoadVector256(p + 18);
                        var weight = Avx.BroadcastScalarToVector256(w + 8);
                        a0 = Fma.MultiplyAdd(a, weight, a0);
                        b0 = Fma.MultiplyAdd(b, weight, b0);
                        c0 = Fma.MultiplyAdd(c, weight, c0);
                        weight = Avx.BroadcastScalarToVector256(w + 9);
                        a1 = Fma.MultiplyAdd(a, weight, a1);
                        b1 = Fma.MultiplyAdd(b, weight, b1);
                        c1 = Fma.MultiplyAdd(c, weight, c1);
                        weight = Avx.BroadcastScalarToVector256(w + 10);
                        a2 = Fma.MultiplyAdd(a, weight, a2);
                        b2 = Fma.MultiplyAdd(b, weight, b2);
                        c2 = Fma.MultiplyAdd(c, weight, c2);
                        weight = Avx.BroadcastScalarToVector256(w + 11);
                        a3 = Fma.MultiplyAdd(a, weight, a3);
                        b3 = Fma.MultiplyAdd(b, weight, b3);
                        c3 = Fma.MultiplyAdd(c, weight, c3);
                    }
                }
            }
            if (end == 4 * _channels)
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
