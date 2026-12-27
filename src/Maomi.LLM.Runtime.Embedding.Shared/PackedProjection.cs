using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding;

// Immutable [output / 16, input, output % 16] FP32 panels. Each SIMD lane
// is an independent output. Full and partial tiles accumulate in the same
// order so grouping unrelated requests cannot change a sentence's result.
internal static class PackedProjection
{
    internal static bool Supported(CpuKernelDispatch cpu) =>
        cpu.Mode == CpuKernelMode.Avx2 && cpu.UsesFma && Avx2.IsSupported && Fma.IsSupported;

    // The first request packs every matrix before tiering can optimize the transpose loop.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Pack(ReadOnlySpan<float> weights, Span<float> packed, int width, CancellationToken ct)
    {
        if (width <= 0 || weights.Length == 0 || weights.Length % (16L * width) != 0 ||
            packed.Length != weights.Length || weights.Overlaps(packed))
            throw new ArgumentException("Invalid embedding panel shape.");
        for (int panel = 0; panel < weights.Length; panel += 16 * width)
        {
            ct.ThrowIfCancellationRequested();
            int k = 0;
            if (Avx.IsSupported)
            {
                for (; k <= width - 8; k += 8)
                {
                    var target = packed[(panel + k * 16)..];
                    Transpose(weights[(panel + k)..], width, target);
                    Transpose(weights[(panel + 8 * width + k)..], width, target[8..]);
                }
            }
            for (; k < width; k++)
                for (int lane = 0; lane < 16; lane++)
                    packed[panel + k * 16 + lane] = weights[panel + lane * width + k];
        }
    }

    // Transpose eight channels from eight rows. Two halves fill a panel.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Transpose(ReadOnlySpan<float> src, int stride, Span<float> dest)
    {
        var x0 = Vector256.Create(src[0..]);
        var x1 = Vector256.Create(src[(1 * stride)..]);
        var x2 = Vector256.Create(src[(2 * stride)..]);
        var x3 = Vector256.Create(src[(3 * stride)..]);
        var x4 = Vector256.Create(src[(4 * stride)..]);
        var x5 = Vector256.Create(src[(5 * stride)..]);
        var x6 = Vector256.Create(src[(6 * stride)..]);
        var x7 = Vector256.Create(src[(7 * stride)..]);
        var lo0 = Avx.UnpackLow(x0, x1);
        var hi0 = Avx.UnpackHigh(x0, x1);
        var lo2 = Avx.UnpackLow(x2, x3);
        var hi2 = Avx.UnpackHigh(x2, x3);
        var lo4 = Avx.UnpackLow(x4, x5);
        var hi4 = Avx.UnpackHigh(x4, x5);
        var lo6 = Avx.UnpackLow(x6, x7);
        var hi6 = Avx.UnpackHigh(x6, x7);
        var a0 = Avx.Shuffle(lo0, lo2, 0x44);
        var b0 = Avx.Shuffle(lo4, lo6, 0x44);
        Avx.Permute2x128(a0, b0, 0x20).CopyTo(dest[0..]);
        Avx.Permute2x128(a0, b0, 0x31).CopyTo(dest[64..]);
        var a1 = Avx.Shuffle(lo0, lo2, 0xee);
        var b1 = Avx.Shuffle(lo4, lo6, 0xee);
        Avx.Permute2x128(a1, b1, 0x20).CopyTo(dest[16..]);
        Avx.Permute2x128(a1, b1, 0x31).CopyTo(dest[80..]);
        var a2 = Avx.Shuffle(hi0, hi2, 0x44);
        var b2 = Avx.Shuffle(hi4, hi6, 0x44);
        Avx.Permute2x128(a2, b2, 0x20).CopyTo(dest[32..]);
        Avx.Permute2x128(a2, b2, 0x31).CopyTo(dest[96..]);
        var a3 = Avx.Shuffle(hi0, hi2, 0xee);
        var b3 = Avx.Shuffle(hi4, hi6, 0xee);
        Avx.Permute2x128(a3, b3, 0x20).CopyTo(dest[48..]);
        Avx.Permute2x128(a3, b3, 0x31).CopyTo(dest[112..]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Project(ReadOnlySpan<float> packed, ReadOnlySpan<float> input,
        Span<float> output, int rows, int width, int stride, CancellationToken ct, CpuKernelDispatch? cpu = null)
    {
        if (width <= 0 || rows <= 0 || packed.Length == 0 || packed.Length % (16L * width) != 0 ||
            stride < packed.Length / width || input.Length != (long)rows * width ||
            output.Length < (rows - 1L) * stride + packed.Length / width ||
            packed.Overlaps(output) || input.Overlaps(output))
            throw new ArgumentException("Invalid packed projection.");
        // With a 4 KiB row stride every broadcast hits the same L1 set.
        // The six-row kernel keeps those rows resident.
        if (Avx512F.IsSupported && rows >= 8 && width >= 384 && width % 1024 != 0 && cpu?.UsesFp32Avx512 == true)
        {
            ProjectWide(packed, input, output, rows, width, stride, ct);
            return;
        }
        // Balance the last seven or eight rows over two tiles to keep
        // the FMA chains independent even for very short sequences.
        int fullRows = rows >= 7 && rows % 6 is 1 or 2 ? rows - 6 : rows;
        for (int col = 0; col < packed.Length / width; col += 16)
        {
            ref float w = ref Unsafe.AsRef(in packed[col * width]);
            if (width >= 384)
                Prefetch(ref w);
            int r = 0;
            if (fullRows >= 6 && width >= 384)
            {
                ct.ThrowIfCancellationRequested();
                Six(ref w, ref Unsafe.AsRef(in input[0]), ref output[col], width, stride, true);
                r = 6;
            }
            for (; r <= fullRows - 6; r += 6)
            {
                ct.ThrowIfCancellationRequested();
                Six(ref w, ref Unsafe.AsRef(in input[r * width]), ref output[r * stride + col], width, stride, false);
            }
            if (r == rows) continue;
            ct.ThrowIfCancellationRequested();
            if (rows - r >= 7)
            {
                Four(ref w, ref Unsafe.AsRef(in input[r * width]), ref output[r * stride + col], width, stride);
                r += 4;
            }
            ref float x = ref Unsafe.AsRef(in input[r * width]);
            ref float y = ref output[r * stride + col];
            switch (rows - r)
            {
                case 5: Five(ref w, ref x, ref y, width, stride); break;
                case 4: Four(ref w, ref x, ref y, width, stride); break;
                case 3: Three(ref w, ref x, ref y, width, stride); break;
                case 2: Two(ref w, ref x, ref y, width, stride); break;
                case 1: One(ref w, ref x, ref y, width); break;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ProjectWide(ReadOnlySpan<float> packed, ReadOnlySpan<float> input,
        Span<float> output, int rows, int width, int stride, CancellationToken ct)
    {
        // Half-page strides alternate between two sets. Limit simultaneous
        // rows on these shapes to avoid evicting input lines before reuse.
        int maxRows = width % 512 == 0 ? 15 : 23;
        int columns = packed.Length / width;
        for (int col = 0; col < columns; col += 16)
        {
            ref float w = ref Unsafe.AsRef(in packed[col * width]);
            // When a single pass is sufficient, stream across panel boundaries.
            if (col == 0 || rows > maxRows)
                Prefetch(ref w);
            int prefetch = rows <= maxRows && col + 16 < columns ? width : width - 32;
            int start = 0;
            while (start < rows)
            {
                ct.ThrowIfCancellationRequested();
                // Leave at least eight independent FMA chains for the last pass.
                int left = rows - start;
                int count = left <= maxRows ? left : Math.Min(maxRows, left - 8);
                Wide(ref w, ref Unsafe.AsRef(in input[start * width]), ref output[start * stride + col],
                    width, stride, count, start == 0 ? prefetch : 0);
                start += count;
            }
        }
    }

    // One accumulator per row. A fixed prefix and groups of eight, four,
    // two and one consume 8..23 rows without padding or rereading the panel.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Wide(ref float w, ref float x, ref float y,
        nint width, int stride, int rows, nint prefetch)
    {
        Vector512<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector512<float> a4 = default, a5 = default, a6 = default, a7 = default;
        Vector512<float> b0 = default, b1 = default, b2 = default, b3 = default;
        Vector512<float> b4 = default, b5 = default, b6 = default, b7 = default;
        Vector512<float> c0 = default, c1 = default, c2 = default, c3 = default;
        Vector512<float> d0 = default, d1 = default, last = default;
        ref float row4 = ref Unsafe.Add(ref x, 4 * width);
        ref float row8 = ref Unsafe.Add(ref x, 8 * width);
        ref float row12 = ref Unsafe.Add(ref x, rows >= 16 ? 12 * width : 0);
        int quad = rows & ~7;
        int pair = rows & ~3;
        ref float quadStart = ref Unsafe.Add(ref x, quad * width);
        ref float pairStart = ref Unsafe.Add(ref x, pair * width);
        ref float final = ref Unsafe.Add(ref x, (rows - 1) * width);
        for (nint k = 0; k < width; k++)
        {
            if (k < prefetch)
                Sse.Prefetch0(Unsafe.AsPointer(ref Unsafe.Add(ref w, 32 * 16)));
            var weight = Vector512.LoadUnsafe(ref w);
            AccumulateFour(weight, ref x, width, ref a0, ref a1, ref a2, ref a3);
            AccumulateFour(weight, ref row4, width, ref a4, ref a5, ref a6, ref a7);
            if (rows >= 16)
            {
                AccumulateFour(weight, ref row8, width, ref b0, ref b1, ref b2, ref b3);
                AccumulateFour(weight, ref row12, width, ref b4, ref b5, ref b6, ref b7);
                row8 = ref Unsafe.Add(ref row8, 1);
                row12 = ref Unsafe.Add(ref row12, 1);
            }
            if ((rows & 4) != 0)
            {
                AccumulateFour(weight, ref quadStart, width, ref c0, ref c1, ref c2, ref c3);
                quadStart = ref Unsafe.Add(ref quadStart, 1);
            }
            if ((rows & 2) != 0)
            {
                d0 = MultiplyAdd(weight, pairStart, d0);
                d1 = MultiplyAdd(weight, Unsafe.Add(ref pairStart, width), d1);
                pairStart = ref Unsafe.Add(ref pairStart, 1);
            }
            if ((rows & 1) != 0)
            {
                last = MultiplyAdd(weight, final, last);
                final = ref Unsafe.Add(ref final, 1);
            }
            w = ref Unsafe.Add(ref w, 16);
            x = ref Unsafe.Add(ref x, 1);
            row4 = ref Unsafe.Add(ref row4, 1);
        }
        StoreFour(ref y, stride, a0, a1, a2, a3);
        StoreFour(ref Unsafe.Add(ref y, 4 * stride), stride, a4, a5, a6, a7);
        if (rows >= 16)
        {
            StoreFour(ref Unsafe.Add(ref y, 8 * stride), stride, b0, b1, b2, b3);
            StoreFour(ref Unsafe.Add(ref y, 12 * stride), stride, b4, b5, b6, b7);
        }
        if ((rows & 4) != 0)
            StoreFour(ref Unsafe.Add(ref y, quad * stride), stride, c0, c1, c2, c3);
        if ((rows & 2) != 0)
        {
            d0.StoreUnsafe(ref y, (nuint)(pair * stride));
            d1.StoreUnsafe(ref y, (nuint)((pair + 1) * stride));
        }
        if ((rows & 1) != 0)
            last.StoreUnsafe(ref y, (nuint)((rows - 1) * stride));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateFour(Vector512<float> weight, ref float x, nint width,
        ref Vector512<float> a, ref Vector512<float> b, ref Vector512<float> c, ref Vector512<float> d)
    {
        a = MultiplyAdd(weight, x, a);
        b = MultiplyAdd(weight, Unsafe.Add(ref x, width), b);
        c = MultiplyAdd(weight, Unsafe.Add(ref x, 2 * width), c);
        d = MultiplyAdd(weight, Unsafe.Add(ref x, 3 * width), d);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreFour(ref float y, int stride,
        Vector512<float> a, Vector512<float> b, Vector512<float> c, Vector512<float> d)
    {
        a.StoreUnsafe(ref y);
        b.StoreUnsafe(ref y, (nuint)stride);
        c.StoreUnsafe(ref y, (nuint)(2 * stride));
        d.StoreUnsafe(ref y, (nuint)(3 * stride));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> MultiplyAdd(Vector512<float> weight, float input, Vector512<float> sum)
        => Avx512F.FusedMultiplyAdd(weight, Vector512.Create(input), sum);

    // Help the hardware prefetcher on the transition to a cold panel.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Prefetch(ref float w)
    {
        for (int i = 0; i < 1024; i += 16)
            Sse.Prefetch0(Unsafe.AsPointer(ref Unsafe.Add(ref w, i)));
    }

    // Only the first pass streams a cold weight panel. Inline the flag
    // so subsequent tiles and narrow attention products use a plain loop.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Six(ref float w, ref float x, ref float y, nint width, int stride, bool prefetch)
    {
        Vector256<float> a0 = default, b0 = default, a1 = default, b1 = default;
        Vector256<float> a2 = default, b2 = default, a3 = default, b3 = default;
        Vector256<float> a4 = default, b4 = default, a5 = default, b5 = default;
        ref float row3 = ref Unsafe.Add(ref x, 3 * width);
        for (nint k = 0; k < width; k++)
        {
            if (prefetch && k < width - 32)
                Sse.Prefetch0(Unsafe.AsPointer(ref Unsafe.Add(ref w, 32 * 16)));
            var lo = Vector256.LoadUnsafe(ref w);
            var hi = Vector256.LoadUnsafe(ref w, 8);
            Accumulate(ref a0, ref b0, lo, hi, x);
            Accumulate(ref a1, ref b1, lo, hi, Unsafe.Add(ref x, width));
            Accumulate(ref a2, ref b2, lo, hi, Unsafe.Add(ref x, 2 * width));
            Accumulate(ref a3, ref b3, lo, hi, row3);
            Accumulate(ref a4, ref b4, lo, hi, Unsafe.Add(ref row3, width));
            Accumulate(ref a5, ref b5, lo, hi, Unsafe.Add(ref row3, 2 * width));
            w = ref Unsafe.Add(ref w, 16);
            x = ref Unsafe.Add(ref x, 1);
            row3 = ref Unsafe.Add(ref row3, 1);
        }
        Store(a0, b0, ref y, 0);
        Store(a1, b1, ref y, stride);
        Store(a2, b2, ref y, 2 * stride);
        Store(a3, b3, ref y, 3 * stride);
        Store(a4, b4, ref y, 4 * stride);
        Store(a5, b5, ref y, 5 * stride);
    }

    // Short sequences spend much of their time in the non-inlined remainder kernels.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Five(ref float w, ref float x, ref float y, nint width, int stride)
    {
        Vector256<float> a0 = default, b0 = default, a1 = default, b1 = default;
        Vector256<float> a2 = default, b2 = default, a3 = default, b3 = default;
        Vector256<float> a4 = default, b4 = default;
        ref float row3 = ref Unsafe.Add(ref x, 3 * width);
        for (nint k = 0; k < width; k++)
        {
            var lo = Vector256.LoadUnsafe(ref w);
            var hi = Vector256.LoadUnsafe(ref w, 8);
            Accumulate(ref a0, ref b0, lo, hi, x);
            Accumulate(ref a1, ref b1, lo, hi, Unsafe.Add(ref x, width));
            Accumulate(ref a2, ref b2, lo, hi, Unsafe.Add(ref x, 2 * width));
            Accumulate(ref a3, ref b3, lo, hi, row3);
            Accumulate(ref a4, ref b4, lo, hi, Unsafe.Add(ref row3, width));
            w = ref Unsafe.Add(ref w, 16);
            x = ref Unsafe.Add(ref x, 1);
            row3 = ref Unsafe.Add(ref row3, 1);
        }
        Store(a0, b0, ref y, 0);
        Store(a1, b1, ref y, stride);
        Store(a2, b2, ref y, 2 * stride);
        Store(a3, b3, ref y, 3 * stride);
        Store(a4, b4, ref y, 4 * stride);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Four(ref float w, ref float x, ref float y, nint width, int stride)
    {
        Vector256<float> a0 = default, b0 = default, a1 = default, b1 = default;
        Vector256<float> a2 = default, b2 = default, a3 = default, b3 = default;
        ref float row3 = ref Unsafe.Add(ref x, 3 * width);
        for (nint k = 0; k < width; k++)
        {
            var lo = Vector256.LoadUnsafe(ref w);
            var hi = Vector256.LoadUnsafe(ref w, 8);
            Accumulate(ref a0, ref b0, lo, hi, x);
            Accumulate(ref a1, ref b1, lo, hi, Unsafe.Add(ref x, width));
            Accumulate(ref a2, ref b2, lo, hi, Unsafe.Add(ref x, 2 * width));
            Accumulate(ref a3, ref b3, lo, hi, row3);
            w = ref Unsafe.Add(ref w, 16);
            x = ref Unsafe.Add(ref x, 1);
            row3 = ref Unsafe.Add(ref row3, 1);
        }
        Store(a0, b0, ref y, 0);
        Store(a1, b1, ref y, stride);
        Store(a2, b2, ref y, 2 * stride);
        Store(a3, b3, ref y, 3 * stride);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Three(ref float w, ref float x, ref float y, nint width, int stride)
    {
        Vector256<float> a0 = default, b0 = default, a1 = default, b1 = default, a2 = default, b2 = default;
        for (int k = 0; k < width; k++)
        {
            var lo = Vector256.LoadUnsafe(ref w);
            var hi = Vector256.LoadUnsafe(ref w, 8);
            Accumulate(ref a0, ref b0, lo, hi, x);
            Accumulate(ref a1, ref b1, lo, hi, Unsafe.Add(ref x, width));
            Accumulate(ref a2, ref b2, lo, hi, Unsafe.Add(ref x, 2 * width));
            w = ref Unsafe.Add(ref w, 16);
            x = ref Unsafe.Add(ref x, 1);
        }
        Store(a0, b0, ref y, 0);
        Store(a1, b1, ref y, stride);
        Store(a2, b2, ref y, 2 * stride);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Two(ref float w, ref float x, ref float y, nint width, int stride)
    {
        Vector256<float> a0 = default, b0 = default, a1 = default, b1 = default;
        for (int k = 0; k < width; k++)
        {
            var lo = Vector256.LoadUnsafe(ref w);
            var hi = Vector256.LoadUnsafe(ref w, 8);
            Accumulate(ref a0, ref b0, lo, hi, x);
            Accumulate(ref a1, ref b1, lo, hi, Unsafe.Add(ref x, width));
            w = ref Unsafe.Add(ref w, 16);
            x = ref Unsafe.Add(ref x, 1);
        }
        Store(a0, b0, ref y, 0);
        Store(a1, b1, ref y, stride);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void One(ref float w, ref float x, ref float y, int width)
    {
        Vector256<float> a = default, b = default;
        for (int k = 0; k < width; k++)
        {
            Accumulate(ref a, ref b, Vector256.LoadUnsafe(ref w), Vector256.LoadUnsafe(ref w, 8), x);
            w = ref Unsafe.Add(ref w, 16);
            x = ref Unsafe.Add(ref x, 1);
        }
        Store(a, b, ref y, 0);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Accumulate(ref Vector256<float> a, ref Vector256<float> b,
        Vector256<float> lo, Vector256<float> hi, float value)
    {
        var x = Vector256.Create(value);
        a = Fma.MultiplyAdd(lo, x, a);
        b = Fma.MultiplyAdd(hi, x, b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(Vector256<float> a, Vector256<float> b, ref float y, int offset)
    {
        a.StoreUnsafe(ref y, (nuint)offset);
        b.StoreUnsafe(ref y, (nuint)(offset + 8));
    }
}
