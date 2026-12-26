using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

// The last three Small and Medium stages use 80-column planar 1x1 projections, with
// bias in a separate Add. Keep the FP32 FMA order across channel blocks.
internal static class WideProjection
{
    // When the first row is flat over a larger interval than the other rows,
    // retain a common sub-run instead of discarding the entire interval.
    // Only narrow the range, so all previously visited rows remain valid.
    internal static int SharedColumns(ReadOnlySpan<float> x, int height, out int first, CancellationToken ct)
    {
        var bits = MemoryMarshal.Cast<float, int>(x);
        first = 1;
        int count = 79;
        for (int pos = 0; pos < bits.Length; pos += 80)
        {
            if ((pos & 1023) == 0) ct.ThrowIfCancellationRequested();
            var row = bits.Slice(pos, 80);
            if (!row.Slice(first, count).ContainsAnyExcept(row[first - 1])) continue;
            int end = first + count;
            int best = 0;
            for (int j = first, run = 0; j < end; j++)
            {
                run = row[j] == row[j - 1] ? run + 1 : 0;
                if (run <= best) continue;
                first = j - run + 1;
                best = run;
            }
            if (best < 8) return 0;
            count = best;
        }
        // A tile contains 24 floats. Heights 3, 6 and 12 divide 24.
        return count - count % (24 / height);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Run(ReadOnlySpan<float> x, ReadOnlySpan<float> weights,
        Span<float> y, int height, CancellationToken ct)
    {
        const int width = 80, tile = 24, block = 256;
        int plane = width * height;
        if (height is not (3 or 6 or 12) || x.IsEmpty || y.IsEmpty ||
            x.Length % plane != 0 || y.Length % (plane * 4) != 0 ||
            x.Length / plane * (long)(y.Length / plane) != weights.Length || x.Overlaps(y) || weights.Overlaps(y))
            throw new ArgumentException("Invalid projection geometry.");
        ct.ThrowIfCancellationRequested();
        int inputs = x.Length / plane, outputs = y.Length / plane;
        int skip = SharedColumns(x, height, out int first, ct);
        int kept = width - skip;
        Span<float> patch = stackalloc float[block * tile];
        for (int c = 0; c < inputs; c += block)
        for (int p = 0; p < kept * height; p += tile)
        {
            ct.ThrowIfCancellationRequested();
            int count = Math.Min(inputs - c, block);
            // A compact tile can span several retained runs on narrow lines.
            for (int j = 0; j < tile;)
            {
                int pos = p + j, n = tile - j;
                if (skip != 0)
                {
                    int gaps = pos < first ? 0 : 1 + (pos - first) / kept;
                    n = Math.Min(n, first + gaps * kept - pos);
                    pos += gaps * skip;
                }
                for (int k = 0; k < count; k++)
                    x.Slice((c + k) * plane + pos, n).CopyTo(patch[(k * tile + j)..]);
                j += n;
            }
            Project(patch[..(count * tile)], weights[c..], y[p..], inputs, outputs, plane, c != 0, ct);
        }
        if (skip == 0) return;
        for (int o = 0; o < outputs; o++)
        {
            if ((o & 31) == 0) ct.ThrowIfCancellationRequested();
            var output = y.Slice(o * plane, plane);
            for (int r = height - 1; r >= 0; r--)
            {
                var src = output.Slice(r * kept, kept);
                var dst = output.Slice(r * width, width);
                src[first..].CopyTo(dst[(first + skip)..]);
                src[..first].CopyTo(dst);
                dst.Slice(first, skip).Fill(dst[first - 1]);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Initial(ref float y, int p, bool load) =>
        load ? Vector256.LoadUnsafe(ref y, (nuint)p) : Vector256<float>.Zero;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Mac(ref Vector256<float> a, ref Vector256<float> b, ref Vector256<float> c,
        Vector256<float> x, Vector256<float> y, Vector256<float> z, float weight)
    {
        var w = Vector256.Create(weight);
        a = Fma.MultiplyAdd(x, w, a);
        b = Fma.MultiplyAdd(y, w, b);
        c = Fma.MultiplyAdd(z, w, c);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Project(ReadOnlySpan<float> patch, ReadOnlySpan<float> weights, Span<float> output,
        int inputs, int outputs, int plane, bool load, CancellationToken ct)
    {
        ref var src = ref MemoryMarshal.GetReference(patch);
        for (int o = 0; o < outputs; o += 4)
        {
            if ((o & 127) == 0) ct.ThrowIfCancellationRequested();
            // The caller validated four complete output planes per group.
            // The final tile ends within each plane and each source tile has
            // exactly one 24-float record per weight in this channel block.
            ref var dst = ref output[o * plane];
            ref var w0 = ref MemoryMarshal.GetReference(weights[(o * inputs)..]);
            ref var w1 = ref Unsafe.Add(ref w0, inputs);
            ref var w2 = ref Unsafe.Add(ref w1, inputs);
            ref var w3 = ref Unsafe.Add(ref w2, inputs);
            var a0 = Initial(ref dst, 0, load);
            var b0 = Initial(ref dst, 8, load);
            var c0 = Initial(ref dst, 16, load);
            var a1 = Initial(ref dst, plane, load);
            var b1 = Initial(ref dst, plane + 8, load);
            var c1 = Initial(ref dst, plane + 16, load);
            var a2 = Initial(ref dst, plane * 2, load);
            var b2 = Initial(ref dst, plane * 2 + 8, load);
            var c2 = Initial(ref dst, plane * 2 + 16, load);
            var a3 = Initial(ref dst, plane * 3, load);
            var b3 = Initial(ref dst, plane * 3 + 8, load);
            var c3 = Initial(ref dst, plane * 3 + 16, load);
            for (nint i = 0, p = 0; p < patch.Length; i++, p += 24)
            {
                var a = Vector256.LoadUnsafe(ref src, (nuint)p);
                var b = Vector256.LoadUnsafe(ref src, (nuint)(p + 8));
                var c = Vector256.LoadUnsafe(ref src, (nuint)(p + 16));
                Mac(ref a0, ref b0, ref c0, a, b, c, Unsafe.Add(ref w0, i));
                Mac(ref a1, ref b1, ref c1, a, b, c, Unsafe.Add(ref w1, i));
                Mac(ref a2, ref b2, ref c2, a, b, c, Unsafe.Add(ref w2, i));
                Mac(ref a3, ref b3, ref c3, a, b, c, Unsafe.Add(ref w3, i));
            }
            a0.StoreUnsafe(ref dst); b0.StoreUnsafe(ref dst, 8); c0.StoreUnsafe(ref dst, 16);
            a1.StoreUnsafe(ref dst, (nuint)plane);
            b1.StoreUnsafe(ref dst, (nuint)(plane + 8));
            c1.StoreUnsafe(ref dst, (nuint)(plane + 16));
            a2.StoreUnsafe(ref dst, (nuint)(2 * plane));
            b2.StoreUnsafe(ref dst, (nuint)(2 * plane + 8));
            c2.StoreUnsafe(ref dst, (nuint)(2 * plane + 16));
            a3.StoreUnsafe(ref dst, (nuint)(3 * plane));
            b3.StoreUnsafe(ref dst, (nuint)(3 * plane + 8));
            c3.StoreUnsafe(ref dst, (nuint)(3 * plane + 16));
        }
    }
}
