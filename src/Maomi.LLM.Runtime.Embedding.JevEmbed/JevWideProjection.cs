using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

// Stream one strip of a long-document projection through worker-local
// storage. K strips update the destination in order, without horizontal sums.
internal static class JevWideProjection
{
    private const int Block = 512;

    internal static unsafe void Project(ReadOnlySpan<float> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int width, int stride, int count, CancellationToken ct)
    {
        if (width is not (896 or 1024 or 2048 or 3072 or 4864) ||
            rows is < 1 or > JevEmbedSpec.MaxTokens || count <= 0 || (count & 15) != 0 ||
            stride < count || weights.Length != (long)width * count || input.Length != rows * width ||
            output.Length < (rows - 1L) * stride + count || input.Overlaps(output) || weights.Overlaps(output))
            throw new ArgumentException("Invalid JevEmbed wide projection shape.");

        // Align both 256-bit loads from each input dimension on one cache line.
        float* storage = stackalloc float[16 * Block + 15];
        var tile = new Span<float>((void*)(((nuint)storage + 63) & ~(nuint)63), 16 * Block);
        if (width >= 3072 && rows >= 640 && count >= 32)
        {
            // FFN down projections can scan up to 19 MiB of input per 16 columns.
            // Reuse a 384 x 512 input slab (at most 768 KiB) across column panels.
            // 384 is a multiple of six so only the last slab can have a row tail.
            const int rowBlock = 384;
            for (int first = 0; first < rows; first += rowBlock)
            {
                int n = Math.Min(rowBlock, rows - first);
                var x = input.Slice(first * width, n * width);
                var y = output[(first * stride)..];
                for (int k = 0; k < width; k += Block)
                for (int col = 0; col < count; col += 16)
                    ProjectBlock(weights, x, y, tile, n, width, stride, col, k, ct);
            }
            return;
        }

        for (int col = 0; col < count; col += 16)
        for (int k = 0; k < width; k += Block)
            ProjectBlock(weights, input, output, tile, rows, width, stride, col, k, ct);
    }

    private static void ProjectBlock(ReadOnlySpan<float> weights, ReadOnlySpan<float> input,
        Span<float> output, Span<float> tile, int rows, int width, int stride, int col, int k, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        int length = Math.Min(Block, width - k);
        for (int i = 0; i < length; i += 8)
        {
            var target = tile[(16 * i)..];
            PackedProjection.Transpose(weights[(col * width + k + i)..], width, target);
            PackedProjection.Transpose(weights[((col + 8) * width + k + i)..], width, target[8..]);
        }

        int r = 0;
        for (; r <= rows - 6; r += 6)
        {
            ct.ThrowIfCancellationRequested();
            Six(ref tile[0], ref Unsafe.AsRef(in input[r * width + k]),
                ref output[r * stride + col], width, stride, length, k != 0);
        }
        if (rows - r >= 2 && r != 0)
        {
            // End the tile at the last input row. Its prefix overlaps rows already
            // computed for this K strip, so only publish the unfinished suffix.
            ct.ThrowIfCancellationRequested();
            int first = rows - 6;
            Span<float> tail = stackalloc float[6 * 16];
            if (k != 0)
            {
                tail[..((r - first) * 16)].Clear();
                for (int i = r; i < rows; i++)
                    output.Slice(i * stride + col, 16).CopyTo(tail[((i - first) * 16)..]);
            }
            Six(ref tile[0], ref Unsafe.AsRef(in input[first * width + k]),
                ref tail[0], width, 16, length, k != 0);
            for (; r < rows; r++)
                tail.Slice((r - first) * 16, 16).CopyTo(output[(r * stride + col)..]);
            return;
        }

        // One leftover row or a final row block smaller than six.
        for (; r < rows; r++)
        {
            var dst = output[(r * stride + col)..];
            var lo = k == 0 ? default : Vector256.Create<float>(dst);
            var hi = k == 0 ? default : Vector256.Create<float>(dst[8..]);
            for (int i = 0; i < length; i++)
            {
                var x = Vector256.Create(input[r * width + k + i]);
                lo = Fma.MultiplyAdd(Vector256.Create<float>(tile[(16 * i)..]), x, lo);
                hi = Fma.MultiplyAdd(Vector256.Create<float>(tile[(16 * i + 8)..]), x, hi);
            }
            lo.CopyTo(dst);
            hi.CopyTo(dst[8..]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Six(ref float w, ref float x, ref float y, nint width, int stride, int length, bool reload)
    {
        Vector256<float> a0 = default, b0 = default, a1 = default, b1 = default;
        Vector256<float> a2 = default, b2 = default, a3 = default, b3 = default;
        Vector256<float> a4 = default, b4 = default, a5 = default, b5 = default;
        if (reload)
        {
            Read(ref y, 0, out a0, out b0);
            Read(ref y, stride, out a1, out b1);
            Read(ref y, 2 * stride, out a2, out b2);
            Read(ref y, 3 * stride, out a3, out b3);
            Read(ref y, 4 * stride, out a4, out b4);
            Read(ref y, 5 * stride, out a5, out b5);
        }
        for (int i = 0; i < length; i++)
        {
            var lo = Vector256.LoadUnsafe(ref w);
            var hi = Vector256.LoadUnsafe(ref w, 8);
            Add(ref a0, ref b0, lo, hi, x);
            Add(ref a1, ref b1, lo, hi, Unsafe.Add(ref x, width));
            Add(ref a2, ref b2, lo, hi, Unsafe.Add(ref x, 2 * width));
            Add(ref a3, ref b3, lo, hi, Unsafe.Add(ref x, 3 * width));
            Add(ref a4, ref b4, lo, hi, Unsafe.Add(ref x, 4 * width));
            Add(ref a5, ref b5, lo, hi, Unsafe.Add(ref x, 5 * width));
            w = ref Unsafe.Add(ref w, 16);
            x = ref Unsafe.Add(ref x, 1);
        }
        Store(a0, b0, ref y, 0);
        Store(a1, b1, ref y, stride);
        Store(a2, b2, ref y, 2 * stride);
        Store(a3, b3, ref y, 3 * stride);
        Store(a4, b4, ref y, 4 * stride);
        Store(a5, b5, ref y, 5 * stride);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Add(ref Vector256<float> a, ref Vector256<float> b,
        Vector256<float> lo, Vector256<float> hi, float value)
    {
        var x = Vector256.Create(value);
        a = Fma.MultiplyAdd(lo, x, a);
        b = Fma.MultiplyAdd(hi, x, b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Read(ref float y, int offset, out Vector256<float> a, out Vector256<float> b)
    {
        a = Vector256.LoadUnsafe(ref y, (nuint)offset);
        b = Vector256.LoadUnsafe(ref y, (nuint)(offset + 8));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(Vector256<float> a, Vector256<float> b, ref float y, int offset)
    {
        a.StoreUnsafe(ref y, (nuint)offset);
        b.StoreUnsafe(ref y, (nuint)(offset + 8));
    }
}
