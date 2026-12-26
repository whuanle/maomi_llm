using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using static Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100Profile;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

internal static class M2M100EncoderProjection
{
    private readonly struct Hidden;
    private readonly struct FeedForward;
    private readonly struct One;
    private readonly struct Two;
    private readonly struct Three;

    private struct Accumulators
    {
        internal Vector256<float> A0, A1, A2, A3;
        internal Vector256<float> B0, B1, B2, B3;
        internal Vector256<float> C0, C1, C2, C3;
    }

    internal static bool TryProject(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, CancellationToken ct)
    {
        if (rows < 2 || cpu.Mode != CpuKernelMode.Avx2 || !cpu.UsesFma || !Avx2.IsSupported || !Fma.IsSupported)
            return false;
        int width = input.Length / rows;
        int columns = output.Length / rows;
        if ((width, columns) is not ((HiddenSize, HiddenSize) or (HiddenSize, FeedForwardSize) or (FeedForwardSize, HiddenSize)))
            return false;
        if (input.Length % rows != 0 || output.Length % rows != 0 ||
            weights.Length != width * columns * sizeof(float) || input.Overlaps(output) ||
            weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid M2M100 projection extent or overlap.");

        var matrix = MemoryMarshal.Cast<byte, float>(weights);
        if (width == HiddenSize)
            Project<Hidden>(matrix, input, output, rows, columns, ct);
        else
            Project<FeedForward>(matrix, input, output, rows, columns, ct);
        ct.ThrowIfCancellationRequested();
        return true;
    }

    private static void Project<TWidth>(ReadOnlySpan<float> matrix, ReadOnlySpan<float> input,
        Span<float> output, int rows, int columns, CancellationToken ct) where TWidth : struct
    {
        int width = typeof(TWidth) == typeof(Hidden) ? HiddenSize : FeedForwardSize;
        // Four 4096-wide FFN weight rows alone consume 64 KiB. Reuse
        // 1024 channels at a time, retaining all eight lanes until the last part.
        const int block = 24;
        Span<Accumulators> sums = stackalloc Accumulators[block / 3];
        for (int col = 0; col < columns; col += 4)
        for (int start = 0; start < rows; start += block)
        {
            ct.ThrowIfCancellationRequested();
            int count = Math.Min(rows - start, block);
            for (int offset = 0; offset < width; offset += HiddenSize)
            {
                ref readonly float weight = ref matrix[col * width + offset];
                int row = 0;
                for (; row <= count - 3; row += 3)
                    Tile<TWidth, Three>(in weight, in input[(start + row) * width + offset],
                        ref output[(start + row) * columns + col], columns, ref sums[row / 3], offset);
                if (count - row == 2)
                    Tile<TWidth, Two>(in weight, in input[(start + row) * width + offset],
                        ref output[(start + row) * columns + col], columns, ref sums[row / 3], offset);
                else if (row < count)
                    Tile<TWidth, One>(in weight, in input[(start + row) * width + offset],
                        ref output[(start + row) * columns + col], columns, ref sums[row / 3], offset);
            }
        }
    }

    // Twelve sums, three activations and a single weight fit the 16 AVX2 registers.
    private static void Tile<TWidth, TRows>(ref readonly float weight, ref readonly float input,
        ref float output, int columns, ref Accumulators previous, int offset)
        where TWidth : struct where TRows : struct
    {
        nuint width = (nuint)(typeof(TWidth) == typeof(Hidden) ? HiddenSize : FeedForwardSize);
        bool two = typeof(TRows) != typeof(One);
        bool three = typeof(TRows) == typeof(Three);
        ref float x = ref Unsafe.AsRef(in input);
        ref float w = ref Unsafe.AsRef(in weight);
        // Only the last input tile can have fewer than three rows. Each load reads eight channels.
        var sums = typeof(TWidth) == typeof(FeedForward) && offset > 0 ? previous : default;
        for (nuint k = 0; k < HiddenSize; k += 8)
        {
            var a = Vector256.LoadUnsafe(ref x, k);
            var b = two ? Vector256.LoadUnsafe(ref x, width + k) : default;
            var c = three ? Vector256.LoadUnsafe(ref x, 2 * width + k) : default;
            var w0 = Vector256.LoadUnsafe(ref w, k);
            sums.A0 = Fma.MultiplyAdd(w0, a, sums.A0);
            if (two) sums.B0 = Fma.MultiplyAdd(w0, b, sums.B0);
            if (three) sums.C0 = Fma.MultiplyAdd(w0, c, sums.C0);
            var w1 = Vector256.LoadUnsafe(ref w, width + k);
            sums.A1 = Fma.MultiplyAdd(w1, a, sums.A1);
            if (two) sums.B1 = Fma.MultiplyAdd(w1, b, sums.B1);
            if (three) sums.C1 = Fma.MultiplyAdd(w1, c, sums.C1);
            var w2 = Vector256.LoadUnsafe(ref w, 2 * width + k);
            sums.A2 = Fma.MultiplyAdd(w2, a, sums.A2);
            if (two) sums.B2 = Fma.MultiplyAdd(w2, b, sums.B2);
            if (three) sums.C2 = Fma.MultiplyAdd(w2, c, sums.C2);
            var w3 = Vector256.LoadUnsafe(ref w, 3 * width + k);
            sums.A3 = Fma.MultiplyAdd(w3, a, sums.A3);
            if (two) sums.B3 = Fma.MultiplyAdd(w3, b, sums.B3);
            if (three) sums.C3 = Fma.MultiplyAdd(w3, c, sums.C3);
        }
        if (typeof(TWidth) == typeof(FeedForward) && offset < FeedForwardSize - HiddenSize)
        {
            previous = sums;
            return;
        }
        Sum(sums.A0, sums.A1, sums.A2, sums.A3).StoreUnsafe(ref output);
        if (two) Sum(sums.B0, sums.B1, sums.B2, sums.B3).StoreUnsafe(ref output, (nuint)columns);
        if (three) Sum(sums.C0, sums.C1, sums.C2, sums.C3).StoreUnsafe(ref output, (nuint)(2 * columns));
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
