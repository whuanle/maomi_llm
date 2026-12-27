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
        Span<float> output, int rows, int width, int stride, CancellationToken ct)
    {
        if (width <= 0 || rows <= 0 || packed.Length == 0 || packed.Length % (16L * width) != 0 ||
            stride < packed.Length / width || input.Length != (long)rows * width ||
            output.Length < (rows - 1L) * stride + packed.Length / width ||
            packed.Overlaps(output) || input.Overlaps(output))
            throw new ArgumentException("Invalid packed projection.");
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
