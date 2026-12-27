using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32;

// Nodes 2..7. Two 2x2 SAME_UPPER convolutions share a ring of two rows.
// The max-pool branch and the second ReLU write directly into Concat.
internal sealed class Stem
{
    private const int Width = 320, Plane = Width * Width, Pitch = Width + 8;
    private readonly float[] _first, _second;

    internal Stem(ReadOnlySpan<float> w1, ReadOnlySpan<float> b1, ReadOnlySpan<float> w2, ReadOnlySpan<float> b2)
    {
        _first = Tile24.Pack(w1, b1, 64, 8);
        _second = Tile24.Pack(w2, b2, 32, 16);
    }

    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal unsafe void Run(ReadOnlySpan<float> x, Span<float> y, int start, int end, CancellationToken ct)
    {
        if (x.Length != 16 * Plane || y.Length != 32 * Plane || start < 0 || end > Width || start >= end)
            throw new ArgumentException("Unexpected detector stem shape.");
        float* rows = stackalloc float[2 * Pitch * 8];
        float* patch = stackalloc float[64 * 24];
        new Span<float>(rows, 2 * Pitch * 8).Clear();
        fixed (float* src = x, dst = y, w1 = _first, w2 = _second)
        {
            float* a = rows;
            float* b = rows + Pitch * 8;
            int prior = 0;
            // Each stripe computes its own one-row halo; workers never read another worker's output.
            for (int r = start; r <= end; r++)
            {
                ct.ThrowIfCancellationRequested();
                int repeated = 0;
                if (r == Width) new Span<float>(b, Pitch * 8).Clear();
                else
                {
                    float* top = src + r * Width;
                    repeated = Conv(top, r == Width - 1 ? null : top + Width, Plane, 16, w1, patch, b, Pitch, 8, r > start ? a : null);
                }
                if (r > start)
                {
                    int offset = (r - 1) * Width;
                    // Both source rows must match their predecessors. A 2x2
                    // tap also reads the next tile's first column, except at
                    // the padded right edge. Never borrow across a stripe.
                    const int last = 1 << ((Width - 1) / 24);
                    int same = repeated & prior;
                    int reuse = same & ((same >> 1) | last);
                    float* output = dst + 16 * Plane + offset;
                    Conv(a, b, Pitch, 8, w2, patch, output, Plane, 16, reuse == 0 ? null : output - Width, reuse);
                    Pool(src + offset, dst + offset, r == Width);
                }
                prior = repeated;
                float* tmp = a; a = b; b = tmp;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe bool EqualRows(float* a, float* b, int plane, int inputs, int col)
    {
        for (int i = 0; i < inputs; i++)
        {
            float* p = a + i * plane + col;
            float* next = b + i * plane + col;
            var diff = Compare(p, next) | Compare(p + 8, next + 8) | Compare(p + 16, next + 16);
            if (!Avx.TestZ(diff.AsInt32(), diff.AsInt32())) return false;
            if (col != Width - 24 && (((int*)p)[24] != ((int*)next)[24] ||
                ((int*)p)[24] != ((int*)p)[24 - Width])) return false;
        }
        return true;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static Vector256<float> Compare(float* row, float* next)
        {
            var value = Avx.LoadVector256(row);
            return (value ^ Avx.LoadVector256(row - Width)) | (value ^ Avx.LoadVector256(next));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe int Conv(float* top, float* bottom, int plane, int inputs, float* weights,
        float* patch, float* dst, int stride, int outputs, float* previous, int reuse = -1)
    {
        int repeated = 0;
        for (int c = 0, bit = 1; c < Width; c += 24, bit <<= 1)
        {
            // The last block may overwrite identical results within this row.
            int col = Math.Min(c, Width - 24);
            if (previous != null && bottom != null && (reuse == -1
                ? EqualRows(top, bottom, plane, inputs, col) : (reuse & bit) != 0))
            {
                repeated |= bit;
                for (int i = 0; i < outputs; i++)
                {
                    int offset = i * stride + col;
                    Avx.Store(dst + offset, Avx.LoadVector256(previous + offset));
                    Avx.Store(dst + offset + 8, Avx.LoadVector256(previous + offset + 8));
                    Avx.Store(dst + offset + 16, Avx.LoadVector256(previous + offset + 16));
                }
                continue;
            }
            for (int i = 0; i < inputs; i++)
            {
                float* p = patch + i * 96;
                int offset = i * plane + col;
                Pair(top + offset, p, col == Width - 24);
                if (bottom != null) Pair(bottom + offset, p + 48, col == Width - 24);
                else new Span<float>(p + 48, 48).Clear();
            }
            Tile24.Project(patch, weights, dst + col, inputs * 4, outputs, stride, true);
        }
        return repeated;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Pair(float* src, float* p, bool edge)
    {
        Avx.Store(p, Avx.LoadVector256(src));
        Avx.Store(p + 8, Avx.LoadVector256(src + 8));
        Avx.Store(p + 16, Avx.LoadVector256(src + 16));
        Avx.Store(p + 24, Avx.LoadVector256(src + 1));
        Avx.Store(p + 32, Avx.LoadVector256(src + 9));
        var last = edge ? Avx2.PermuteVar8x32(Avx.LoadVector256(src + 16),
            Vector256.Create(1,2,3,4,5,6,7,0)).WithElement(7, 0f) : Avx.LoadVector256(src + 17);
        Avx.Store(p + 40, last);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Pool(float* src, float* dst, bool edge)
    {
        for (int i = 0; i < 16; i++, src += Plane, dst += Plane)
        {
            float* next = edge ? src : src + Width;
            int c = 0;
            for (; c < Width - 8; c += 8)
            {
                var a = Avx.LoadVector256(src + c);
                var b = Avx.LoadVector256(src + c + 1);
                var d = Avx.LoadVector256(next + c);
                var e = Avx.LoadVector256(next + c + 1);
                if (Avx.MoveMask(Avx.CompareUnordered(a, b) | Avx.CompareUnordered(d, e)) != 0) break;
                Avx.Store(dst + c, Avx.Max(Avx.Max(a,b), Avx.Max(d,e)));
            }
            for (; c < Width; c++)
            {
                int right = Math.Min(c + 1, Width - 1);
                dst[c] = Math.Max(Math.Max(src[c], src[right]), Math.Max(next[c], next[right]));
            }
        }
    }
}
