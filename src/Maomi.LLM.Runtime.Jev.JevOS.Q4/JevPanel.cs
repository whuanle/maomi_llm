using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

internal static class JevPanel
{
    internal static bool TryProject(CpuKernelDispatch cpu, ReadOnlySpan<float> panel, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, CancellationToken ct)
    {
        if (!cpu.UsesFma || cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || !Fma.IsSupported ||
            rows is < 2 or > 1024 ||
            panel.Length is not (4 * 896 or 4 * 1024 or 4 * 1536 or 4 * 2048 or 4 * 3072 or 4 * 4608 or 4 * 4864 or 4 * 6144)) return false;
        int width = panel.Length / 4;
        if (stride < 4 || input.Length != rows * width || output.Length < (long)(rows - 1) * stride + 4 ||
            panel.Overlaps(output) || input.Overlaps(output)) throw new ArgumentException("Invalid Jev projection panel.");
        ref float w = ref MemoryMarshal.GetReference(panel);
        ref float x = ref MemoryMarshal.GetReference(input);
        ref float y = ref MemoryMarshal.GetReference(output);
        int full = rows - rows % 3;
        int r = 0;
        if (width >= 3072 && full >= 6)
        {
            Down(ref w, ref x, ref y, full, stride, width, ct);
            r = full;
        }
        for (; r < full; r += 3)
        {
            ct.ThrowIfCancellationRequested();
            Tile<Three>(ref w, ref Unsafe.Add(ref x, r * width), ref Unsafe.Add(ref y, r * stride), width, stride);
        }
        if (rows - r == 2) Tile<Two>(ref w, ref Unsafe.Add(ref x, r * width), ref Unsafe.Add(ref y, r * stride), width, stride);
        if (rows - r == 1) Tile<One>(ref w, ref Unsafe.Add(ref x, r * width), ref Unsafe.Add(ref y, r * stride), width, stride);
        ct.ThrowIfCancellationRequested();
        return true;
    }

    // Specialize the one- and two-row tails. Each load covers eight elements
    // inside a checked row. The CLR eliminates the unused input rows.
    private readonly struct One;
    private readonly struct Two;
    private readonly struct Three;

    private static void Tile<T>(ref float w0, ref float x0, ref float output, int width, int stride) where T : struct
    {
        ref float w1 = ref Unsafe.Add(ref w0, width);
        ref float w2 = ref Unsafe.Add(ref w1, width);
        ref float w3 = ref Unsafe.Add(ref w2, width);
        ref float x1 = ref Unsafe.Add(ref x0, typeof(T) == typeof(One) ? 0 : width);
        ref float x2 = ref Unsafe.Add(ref x1, typeof(T) == typeof(Three) ? width : 0);
        Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
        Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
        for (nuint k = 0; k < (nuint)width; k += 8)
        {
            var a = Vector256.LoadUnsafe(ref x0, k);
            var b = typeof(T) == typeof(One) ? default : Vector256.LoadUnsafe(ref x1, k);
            var c = typeof(T) != typeof(Three) ? default : Vector256.LoadUnsafe(ref x2, k);
            var w = Vector256.LoadUnsafe(ref w0, k);
            a0 = Fma.MultiplyAdd(w, a, a0);
            if (typeof(T) != typeof(One)) b0 = Fma.MultiplyAdd(w, b, b0);
            if (typeof(T) == typeof(Three)) c0 = Fma.MultiplyAdd(w, c, c0);
            w = Vector256.LoadUnsafe(ref w1, k);
            a1 = Fma.MultiplyAdd(w, a, a1);
            if (typeof(T) != typeof(One)) b1 = Fma.MultiplyAdd(w, b, b1);
            if (typeof(T) == typeof(Three)) c1 = Fma.MultiplyAdd(w, c, c1);
            w = Vector256.LoadUnsafe(ref w2, k);
            a2 = Fma.MultiplyAdd(w, a, a2);
            if (typeof(T) != typeof(One)) b2 = Fma.MultiplyAdd(w, b, b2);
            if (typeof(T) == typeof(Three)) c2 = Fma.MultiplyAdd(w, c, c2);
            w = Vector256.LoadUnsafe(ref w3, k);
            a3 = Fma.MultiplyAdd(w, a, a3);
            if (typeof(T) != typeof(One)) b3 = Fma.MultiplyAdd(w, b, b3);
            if (typeof(T) == typeof(Three)) c3 = Fma.MultiplyAdd(w, c, c3);
        }
        Reduce(a0, a1, a2, a3).StoreUnsafe(ref output);
        if (typeof(T) != typeof(One)) Reduce(b0, b1, b2, b3).StoreUnsafe(ref output, (nuint)stride);
        if (typeof(T) == typeof(Three)) Reduce(c0, c1, c2, c3).StoreUnsafe(ref output, (nuint)(stride * 2));
    }

    // Reuse a 9.5 or 12 KiB slice across at most 60 rows of the down
    // projection, keeping the eight FP32 lanes until all
    // slices have been accumulated. Both dimensions divide their steps exactly
    // except the last row group, which still contains complete triples.
    private static void Down(ref float weights, ref float input, ref float output,
        int rows, int stride, int width, CancellationToken ct)
    {
        int step = width == 4864 ? 608 : 768;
        Span<Vector256<float>> partial = stackalloc Vector256<float>[4 * Math.Min(60, rows)];
        for (int start = 0; start < rows; start += 60)
        {
            int n = Math.Min(rows - start, 60);
            partial[..(n * 4)].Clear();
            for (int k0 = 0; k0 < width; k0 += step)
            {
                ct.ThrowIfCancellationRequested();
                ref float w0 = ref Unsafe.Add(ref weights, k0);
                ref float w1 = ref Unsafe.Add(ref w0, width);
                ref float w2 = ref Unsafe.Add(ref w1, width);
                ref float w3 = ref Unsafe.Add(ref w2, width);
                for (int r = 0; r < n; r += 3)
                {
                    ref float x0 = ref Unsafe.Add(ref input, (r + start) * width + k0);
                    ref float x1 = ref Unsafe.Add(ref x0, width);
                    ref float x2 = ref Unsafe.Add(ref x1, width);
                    Vector256<float> a0 = partial[r * 4 + 0], a1 = partial[r * 4 + 1], a2 = partial[r * 4 + 2], a3 = partial[r * 4 + 3];
                    Vector256<float> b0 = partial[r * 4 + 4], b1 = partial[r * 4 + 5], b2 = partial[r * 4 + 6], b3 = partial[r * 4 + 7];
                    Vector256<float> c0 = partial[r * 4 + 8], c1 = partial[r * 4 + 9], c2 = partial[r * 4 + 10], c3 = partial[r * 4 + 11];
                    for (nuint k = 0; k < (nuint)step; k += 8)
                    {
                        var a = Vector256.LoadUnsafe(ref x0, k);
                        var b = Vector256.LoadUnsafe(ref x1, k);
                        var c = Vector256.LoadUnsafe(ref x2, k);
                        var w = Vector256.LoadUnsafe(ref w0, k);
                        a0 = Fma.MultiplyAdd(w, a, a0);
                        b0 = Fma.MultiplyAdd(w, b, b0);
                        c0 = Fma.MultiplyAdd(w, c, c0);
                        w = Vector256.LoadUnsafe(ref w1, k);
                        a1 = Fma.MultiplyAdd(w, a, a1);
                        b1 = Fma.MultiplyAdd(w, b, b1);
                        c1 = Fma.MultiplyAdd(w, c, c1);
                        w = Vector256.LoadUnsafe(ref w2, k);
                        a2 = Fma.MultiplyAdd(w, a, a2);
                        b2 = Fma.MultiplyAdd(w, b, b2);
                        c2 = Fma.MultiplyAdd(w, c, c2);
                        w = Vector256.LoadUnsafe(ref w3, k);
                        a3 = Fma.MultiplyAdd(w, a, a3);
                        b3 = Fma.MultiplyAdd(w, b, b3);
                        c3 = Fma.MultiplyAdd(w, c, c3);
                    }
                    partial[r * 4 + 0] = a0; partial[r * 4 + 1] = a1; partial[r * 4 + 2] = a2; partial[r * 4 + 3] = a3;
                    partial[r * 4 + 4] = b0; partial[r * 4 + 5] = b1; partial[r * 4 + 6] = b2; partial[r * 4 + 7] = b3;
                    partial[r * 4 + 8] = c0; partial[r * 4 + 9] = c1; partial[r * 4 + 10] = c2; partial[r * 4 + 11] = c3;
                }
            }
            for (int r = 0; r < n; r++)
            {
                var p = partial.Slice(r * 4, 4);
                Reduce(p[0], p[1], p[2], p[3]).StoreUnsafe(ref output, (nuint)((start + r) * stride));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Reduce(Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        // Transpose both halves together so each addition advances four dots.
        var ab0 = Avx.UnpackLow(a, b);
        var ab1 = Avx.UnpackHigh(a, b);
        var cd0 = Avx.UnpackLow(c, d);
        var cd1 = Avx.UnpackHigh(c, d);
        var x = Avx.Shuffle(ab0, cd0, 0x44);
        var y = Avx.Shuffle(ab0, cd0, 0xee);
        var z = Avx.Shuffle(ab1, cd1, 0x44);
        var t = Avx.Shuffle(ab1, cd1, 0xee);
        return Vector128<float>.Zero + x.GetLower() + y.GetLower() + z.GetLower() + t.GetLower()
            + x.GetUpper() + y.GetUpper() + z.GetUpper() + t.GetUpper();
    }
}
