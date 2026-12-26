using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

internal static class MarianF32
{
    private readonly struct Hidden;
    private readonly struct FeedForward;
    private readonly struct One;
    private readonly struct Two;
    private readonly struct Three;

    internal static bool TryProject(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights,
        ReadOnlySpan<float> input, Span<float> output, int rows, CancellationToken ct)
        => TryProjectCore(cpu, weights, input, output, rows, null, ct);

    internal static bool TryProject(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights,
        ReadOnlySpan<float> input, Span<float> output, int rows, int outputStride, CancellationToken ct)
        => TryProjectCore(cpu, weights, input, output, rows, outputStride, ct);

    private static bool TryProjectCore(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights,
        ReadOnlySpan<float> input, Span<float> output, int rows, int? outputStride, CancellationToken ct)
    {
        if (rows < 1 || cpu.Mode != CpuKernelMode.Avx2 || !cpu.UsesFma || !Avx2.IsSupported || !Fma.IsSupported)
            return false;
        int width = input.Length / rows;
        if (width is not (512 or 2048)) return false;
        // A parallel shard owns only its weight rows, even when the output spans later shards.
        int rowBytes = width * sizeof(float);
        int columns = weights.Length / rowBytes;
        int stride = outputStride ?? columns;
        if (input.Length % rows != 0 || weights.Length % rowBytes != 0 || stride < columns ||
            (long)(rows - 1) * stride + columns > output.Length ||
            (!outputStride.HasValue && output.Length != (long)rows * columns) || input.Overlaps(output) ||
            weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid Marian F32 projection storage.");
        if (columns < 4) return false;

        var matrix = MemoryMarshal.Cast<byte, float>(weights);
        if (width == 512)
            Project<Hidden>(matrix, input, output, rows, columns, stride, ct);
        else
            Project<FeedForward>(matrix, input, output, rows, columns, stride, ct);
        ct.ThrowIfCancellationRequested();
        return true;
    }

    private static void Project<TWidth>(ReadOnlySpan<float> matrix, ReadOnlySpan<float> input,
        Span<float> output, int rows, int columns, int stride, CancellationToken ct) where TWidth : struct
    {
        int width = typeof(TWidth) == typeof(Hidden) ? 512 : 2048;
        // A single decoder row can keep eight independent sums in flight.
        if (rows == 1 && columns >= 8)
        {
            for (int col = 0; col < columns; col += 8)
            {
                ct.ThrowIfCancellationRequested();
                col = Math.Min(col, columns - 8);
                Single<TWidth>(in matrix[col * width], in input[0], ref output[col]);
            }
            return;
        }
        for (int col = 0; col < columns; col += 4)
        {
            // Overlap the last four columns to include the padding logit in finite checks.
            col = Math.Min(col, columns - 4);
            ref readonly float w = ref matrix[col * width];
            int row = 0;
            ct.ThrowIfCancellationRequested();
            for (; row <= rows - 3; row += 3)
            {
                if ((row & 15) == 15) ct.ThrowIfCancellationRequested();
                Tile<TWidth, Three>(in w, in input[row * width], ref output[row * stride + col], stride);
            }
            if (rows - row == 2)
                Tile<TWidth, Two>(in w, in input[row * width], ref output[row * stride + col], stride);
            else if (row < rows)
                Tile<TWidth, One>(in w, in input[row * width], ref output[row * stride + col], stride);
        }
    }

    private static void Single<TWidth>(ref readonly float weight, ref readonly float input,
        ref float output) where TWidth : struct
    {
        nuint width = (nuint)(typeof(TWidth) == typeof(Hidden) ? 512 : 2048);
        ref float x = ref Unsafe.AsRef(in input);
        ref float w = ref Unsafe.AsRef(in weight);
        Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
        for (nuint k = 0; k < width; k += 8)
        {
            var a = Vector256.LoadUnsafe(ref x, k);
            a0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref w, k), a, a0);
            a1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref w, width + k), a, a1);
            a2 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref w, 2 * width + k), a, a2);
            a3 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref w, 3 * width + k), a, a3);
            b0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref w, 4 * width + k), a, b0);
            b1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref w, 5 * width + k), a, b1);
            b2 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref w, 6 * width + k), a, b2);
            b3 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref w, 7 * width + k), a, b3);
        }
        Sum(a0, a1, a2, a3).StoreUnsafe(ref output);
        Sum(b0, b1, b2, b3).StoreUnsafe(ref output, 4);
    }

    // Twelve independent sums, three input vectors and one weight fit AVX2.
    private static void Tile<TWidth, TRows>(ref readonly float weight, ref readonly float input,
        ref float output, int stride) where TWidth : struct where TRows : struct
    {
        nuint width = (nuint)(typeof(TWidth) == typeof(Hidden) ? 512 : 2048);
        bool two = typeof(TRows) != typeof(One);
        bool three = typeof(TRows) == typeof(Three);
        ref float x = ref Unsafe.AsRef(in input);
        ref float w = ref Unsafe.AsRef(in weight);
        Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
        Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
        for (nuint k = 0; k < width; k += 8)
        {
            var a = Vector256.LoadUnsafe(ref x, k);
            var b = two ? Vector256.LoadUnsafe(ref x, width + k) : default;
            var c = three ? Vector256.LoadUnsafe(ref x, 2 * width + k) : default;
            var w0 = Vector256.LoadUnsafe(ref w, k);
            a0 = Fma.MultiplyAdd(w0, a, a0);
            if (two) b0 = Fma.MultiplyAdd(w0, b, b0);
            if (three) c0 = Fma.MultiplyAdd(w0, c, c0);
            var w1 = Vector256.LoadUnsafe(ref w, width + k);
            a1 = Fma.MultiplyAdd(w1, a, a1);
            if (two) b1 = Fma.MultiplyAdd(w1, b, b1);
            if (three) c1 = Fma.MultiplyAdd(w1, c, c1);
            var w2 = Vector256.LoadUnsafe(ref w, 2 * width + k);
            a2 = Fma.MultiplyAdd(w2, a, a2);
            if (two) b2 = Fma.MultiplyAdd(w2, b, b2);
            if (three) c2 = Fma.MultiplyAdd(w2, c, c2);
            var w3 = Vector256.LoadUnsafe(ref w, 3 * width + k);
            a3 = Fma.MultiplyAdd(w3, a, a3);
            if (two) b3 = Fma.MultiplyAdd(w3, b, b3);
            if (three) c3 = Fma.MultiplyAdd(w3, c, c3);
        }
        Sum(a0, a1, a2, a3).StoreUnsafe(ref output);
        if (two) Sum(b0, b1, b2, b3).StoreUnsafe(ref output, (nuint)stride);
        if (three) Sum(c0, c1, c2, c3).StoreUnsafe(ref output, (nuint)(2 * stride));
    }

    // Transpose four independent results so each lane follows MappedLinear's 0..7 sum order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Sum(Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        var abLow = Avx.UnpackLow(a, b);
        var abHigh = Avx.UnpackHigh(a, b);
        var cdLow = Avx.UnpackLow(c, d);
        var cdHigh = Avx.UnpackHigh(c, d);
        var lane04 = Avx.Shuffle(abLow, cdLow, 0x44);
        var lane15 = Avx.Shuffle(abLow, cdLow, 0xee);
        var lane26 = Avx.Shuffle(abHigh, cdHigh, 0x44);
        var lane37 = Avx.Shuffle(abHigh, cdHigh, 0xee);
        return Vector128<float>.Zero + lane04.GetLower() + lane15.GetLower() + lane26.GetLower() + lane37.GetLower()
            + lane04.GetUpper() + lane15.GetUpper() + lane26.GetUpper() + lane37.GetUpper();
    }
}
