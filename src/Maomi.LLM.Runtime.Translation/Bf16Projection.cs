using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Translation;

// BF16 weights are read directly from the model mapping.
internal static class Bf16Projection
{
    internal static bool TryProject(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, bool segmented, CancellationToken ct)
    {
        if (!cpu.UsesFma || !Fma.IsSupported || !Avx2.IsSupported || cpu.Mode != CpuKernelMode.Avx2 ||
            rows is < 1 or > 513 || input.Length % rows != 0 || output.Length % rows != 0) return false;
        int width = input.Length / rows, columns = output.Length / rows;
        if (width is not (1536 or 2048 or 6144) || columns < 4 || columns % 4 != 0)
            return false;
        if ((long)width * columns * 2 != weights.Length || input.Overlaps(output) ||
            weights.Overlaps(MemoryMarshal.AsBytes(output))) throw new ArgumentException("Invalid translation projection layout.");
        // The three validated widths are divisible by both 256 and eight.
        // All unsafe accesses below are inside the checked row and column slices.
        var bits = MemoryMarshal.Cast<byte, ushort>(weights);
        Project(bits, input, output, rows, width, columns, columns, segmented ? 256 : width, ct);
        return true;
    }

    // A partition writes only its own columns of each row. The row stride stays
    // equal to the full matrix width, even for the last partition.
    internal static void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, bool segmented, CancellationToken ct)
    {
        if (rows < 1 || input.Length % rows != 0 || count < 4 || count % 4 != 0 || stride < count ||
            (long)(rows - 1) * stride + count > output.Length)
            throw new ArgumentException("Invalid projection partition.");
        int width = input.Length / rows;
        if (width is not (1536 or 2048 or 6144) || weights.Length != 2L * width * count)
            throw new ArgumentException("Invalid partition weights.");
        Project(MemoryMarshal.Cast<byte, ushort>(weights), input, output, rows, width, stride, count, segmented ? 256 : width, ct);
    }

    private static void Project(ReadOnlySpan<ushort> bits, ReadOnlySpan<float> input, Span<float> output,
        int rows, int width, int columns, int count, int step, CancellationToken ct)
    {
        if (rows == 1)
        {
            Decode(bits, input, output[..count], width, step, ct);
            ct.ThrowIfCancellationRequested();
            return;
        }
        // PLaMo and IndexTranslate round each 256-wide partial. Reuse that
        // exact boundary to expand weights once per group of input rows.
        // Short matrices do not amortize packing. Whole-row sums stay direct.
        if (step == 256 && rows >= 27)
        {
            // Bound the activation working set and leave at least 31 rows
            // for the last group. A 60-row group has no three-row tail.
            while (rows > 90)
            {
                ProjectTiles(bits, input, output, 60, width, columns, count, ct);
                input = input[(60 * width)..];
                output = output[(60 * columns)..];
                rows -= 60;
            }
            ProjectTiles(bits, input, output, rows, width, columns, count, ct);
            return;
        }
        int fullRows = rows - rows % 3;
        for (int col = 0; col < count; col += 4)
        {
            var panel = bits.Slice(col * width, 4 * width);
            for (int row = 0; row < fullRows; row += 3)
            {
                ct.ThrowIfCancellationRequested();
                Multiply<ThreeRows>(panel, input.Slice(row * width, 3 * width), output[(row * columns + col)..], width, columns, step);
            }
            // Keep the same four weight rows hot without recomputing previous outputs.
            if (fullRows == rows) continue;
            ct.ThrowIfCancellationRequested();
            var tail = input[(fullRows * width)..];
            var destination = output[(fullRows * columns + col)..];
            if (rows - fullRows == 2)
                Multiply<TwoRows>(panel, tail, destination, width, columns, step);
            else
                Decode(panel, tail, destination[..4], width, step, ct);
        }
        ct.ThrowIfCancellationRequested();
    }

    private static unsafe void ProjectTiles(ReadOnlySpan<ushort> bits, ReadOnlySpan<float> input, Span<float> output,
        int rows, int width, int columns, int count, CancellationToken ct)
    {
        // The caller limits rows to 90. A 4 KiB panel and at most
        // 90 four-column sums stay on this worker's stack. Each of the
        // four 256-float columns starts at a 32-byte aligned address.
        byte* raw = stackalloc byte[4096 + 31];
        Span<Vector256<float>> packed = new((void*)(((nuint)raw + 31) & ~(nuint)31), 128);
        int full = rows - rows % 3;
        Span<Vector256<double>> sums = stackalloc Vector256<double>[full];
        ref var tile = ref Unsafe.As<Vector256<float>, float>(ref MemoryMarshal.GetReference(packed));
        ref var x = ref MemoryMarshal.GetReference(input);
        for (int col = 0; col < count; col += 4)
        {
            sums.Clear();
            var panel = bits.Slice(col * width, width * 4);
            ref var w = ref MemoryMarshal.GetReference(panel);
            for (int start = 0; start < width; start += 256)
            {
                ct.ThrowIfCancellationRequested();
                for (int k = 0; k < 256; k += 8)
                {
                    packed[k / 8] = Expand(ref w, k + start);
                    packed[k / 8 + 32] = Expand(ref w, k + start + width);
                    packed[k / 8 + 64] = Expand(ref w, k + start + 2 * width);
                    packed[k / 8 + 96] = Expand(ref w, k + start + 3 * width);
                }
                // full is a multiple of three, width is a multiple of 256.
                // Every vector load stays within the current row or panel.
                for (int r = 0; r < full; r += 3)
                {
                    ref float p = ref Unsafe.Add(ref x, r * width + start);
                    ref float q = ref Unsafe.Add(ref p, width);
                    ref float t = ref Unsafe.Add(ref q, width);
                    Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
                    Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
                    Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
                    for (nuint k = 0; k < 256; k += 8)
                    {
                        var a = Vector256.LoadUnsafe(ref p, k);
                        var b = Vector256.LoadUnsafe(ref q, k);
                        var c = Vector256.LoadUnsafe(ref t, k);
                        var v0 = Vector256.LoadUnsafe(ref tile, k);
                        a0 = Fma.MultiplyAdd(v0, a, a0);
                        b0 = Fma.MultiplyAdd(v0, b, b0);
                        c0 = Fma.MultiplyAdd(v0, c, c0);
                        var v1 = Vector256.LoadUnsafe(ref tile, k + 256);
                        a1 = Fma.MultiplyAdd(v1, a, a1);
                        b1 = Fma.MultiplyAdd(v1, b, b1);
                        c1 = Fma.MultiplyAdd(v1, c, c1);
                        var v2 = Vector256.LoadUnsafe(ref tile, k + 512);
                        a2 = Fma.MultiplyAdd(v2, a, a2);
                        b2 = Fma.MultiplyAdd(v2, b, b2);
                        c2 = Fma.MultiplyAdd(v2, c, c2);
                        var v3 = Vector256.LoadUnsafe(ref tile, k + 768);
                        a3 = Fma.MultiplyAdd(v3, a, a3);
                        b3 = Fma.MultiplyAdd(v3, b, b3);
                        c3 = Fma.MultiplyAdd(v3, c, c3);
                    }
                    sums[r] += Sum(a0, a1, a2, a3);
                    sums[r + 1] += Sum(b0, b1, b2, b3);
                    sums[r + 2] += Sum(c0, c1, c2, c3);
                }
            }
            for (int r = 0; r < full; r++)
                Avx.ConvertToVector128Single(sums[r]).CopyTo(output[(r * columns + col)..]);
            if (rows - full == 1)
                Decode(panel, input[(full * width)..], output.Slice(full * columns + col, 4), width, 256, ct);
            else if (rows - full == 2)
                Multiply<TwoRows>(panel, input[(full * width)..], output[(full * columns + col)..], width, columns, 256);
        }
        ct.ThrowIfCancellationRequested();
    }

    private static void Decode(ReadOnlySpan<ushort> bits, ReadOnlySpan<float> input,
        Span<float> output, int width, int step, CancellationToken ct)
    {
        ref float x = ref MemoryMarshal.GetReference(input);
        for (int col = 0; col < output.Length; col += 4)
        {
            ct.ThrowIfCancellationRequested();
            ref ushort w = ref MemoryMarshal.GetReference(bits.Slice(col * width, 4 * width));
            Vector256<double> total = default;
            for (int start = 0; start < width; start += step)
            {
                Vector256<float> a = default, b = default, c = default, d = default;
                for (int k = start; k < start + step; k += 8)
                {
                    var v = Vector256.LoadUnsafe(ref x, (nuint)k);
                    a = Fma.MultiplyAdd(Expand(ref w, k), v, a);
                    b = Fma.MultiplyAdd(Expand(ref w, k + width), v, b);
                    c = Fma.MultiplyAdd(Expand(ref w, k + 2 * width), v, c);
                    d = Fma.MultiplyAdd(Expand(ref w, k + 3 * width), v, d);
                }
                total += Sum(a, b, c, d);
            }
            Avx.ConvertToVector128Single(total).CopyTo(output[col..]);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Expand(ref ushort w, int k)
        => Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(Vector128.LoadUnsafe(ref w, (nuint)k)), 16).AsSingle();

    private readonly struct TwoRows;
    private readonly struct ThreeRows;

    private static void Multiply<TBatch>(ReadOnlySpan<ushort> panel, ReadOnlySpan<float> input, Span<float> output,
        int width, int columns, int step) where TBatch : struct
    {
        bool three = typeof(TBatch) == typeof(ThreeRows);
        ref float x = ref MemoryMarshal.GetReference(input);
        ref ushort w = ref MemoryMarshal.GetReference(panel);
        Vector256<double> sa = default, sb = default, sc = default;
        for (int start = 0; start < width; start += step)
        {
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
            Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
            for (int k = start; k < start + step; k += 8)
            {
                var a = Vector256.LoadUnsafe(ref x, (nuint)k);
                var b = Vector256.LoadUnsafe(ref x, (nuint)(k + width));
                var c = three ? Vector256.LoadUnsafe(ref x, (nuint)(k + width * 2)) : default;
                var v0 = Expand(ref w, k);
                a0 = Fma.MultiplyAdd(v0, a, a0);
                b0 = Fma.MultiplyAdd(v0, b, b0);
                if (three) c0 = Fma.MultiplyAdd(v0, c, c0);
                var v1 = Expand(ref w, k + width);
                a1 = Fma.MultiplyAdd(v1, a, a1);
                b1 = Fma.MultiplyAdd(v1, b, b1);
                if (three) c1 = Fma.MultiplyAdd(v1, c, c1);
                var v2 = Expand(ref w, k + 2 * width);
                a2 = Fma.MultiplyAdd(v2, a, a2);
                b2 = Fma.MultiplyAdd(v2, b, b2);
                if (three) c2 = Fma.MultiplyAdd(v2, c, c2);
                var v3 = Expand(ref w, k + 3 * width);
                a3 = Fma.MultiplyAdd(v3, a, a3);
                b3 = Fma.MultiplyAdd(v3, b, b3);
                if (three) c3 = Fma.MultiplyAdd(v3, c, c3);
            }
            sa += Sum(a0, a1, a2, a3);
            sb += Sum(b0, b1, b2, b3);
            if (three) sc += Sum(c0, c1, c2, c3);
        }
        Avx.ConvertToVector128Single(sa).CopyTo(output);
        Avx.ConvertToVector128Single(sb).CopyTo(output[columns..]);
        if (three) Avx.ConvertToVector128Single(sc).CopyTo(output[(2 * columns)..]);
    }

    // Transpose four independent outputs, then sum in the original lane
    // order. Each 256-wide partial is rounded to F32 before widening.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> Sum(Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        var ab0 = Avx.UnpackLow(a, b);
        var ab1 = Avx.UnpackHigh(a, b);
        var cd0 = Avx.UnpackLow(c, d);
        var cd1 = Avx.UnpackHigh(c, d);
        var x0 = Avx.Shuffle(ab0, cd0, 0x44);
        var x1 = Avx.Shuffle(ab0, cd0, 0xee);
        var x2 = Avx.Shuffle(ab1, cd1, 0x44);
        var x3 = Avx.Shuffle(ab1, cd1, 0xee);
        var sum = Vector128<float>.Zero + x0.GetLower() + x1.GetLower() + x2.GetLower() + x3.GetLower()
            + x0.GetUpper() + x1.GetUpper() + x2.GetUpper() + x3.GetUpper();
        return Avx.ConvertToVector256Double(sum);
    }
}
