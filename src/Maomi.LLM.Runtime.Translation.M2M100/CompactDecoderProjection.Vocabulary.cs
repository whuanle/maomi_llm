using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using static Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100Profile;

namespace Maomi.LLM.Runtime.Models;

internal sealed partial class CompactDecoderProjection
{
    // Each group of four output columns expands once for up to three independent
    // hidden states. Further rows consume the same tile while it is still hot.
    internal static void ProjectVocabulary(ReadOnlySpan<ushort> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, CancellationToken ct) =>
        ProjectBatch(weights, input, output, rows, HiddenSize, ct);

    internal static void ProjectBatch(ReadOnlySpan<ushort> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int width, CancellationToken ct)
    {
        if (width is not (HiddenSize or FeedForwardSize) || rows is < 1 or > VocabularyBatch.Capacity || input.Length != rows * width ||
            output.Length % (4 * rows) != 0 || weights.Length != (long)(output.Length / rows) * (width + 1) ||
            input.Overlaps(output) || MemoryMarshal.AsBytes(weights).Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid compact batch projection dimensions.");
        int columns = output.Length / rows;
        for (int col = 0; col < columns; col += 4)
        {
            if ((col & 31) == 0) ct.ThrowIfCancellationRequested();
            var tile = weights.Slice(col * (width + 1), 4 * (width + 1));
            if (tile[^4] == 0)
                ProjectRows<Nonzero>(tile, input, output[col..], rows, columns, width);
            else
                ProjectRows<WithZero>(tile, input, output[col..], rows, columns, width);
        }
    }

    private static void ProjectRows<T>(ReadOnlySpan<ushort> tile, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int width) where T : struct
    {
        int row = 0;
        for (; row + 2 < rows; row += 3)
            ProjectThree<T>(tile, input[(row * width)..], output[(row * stride)..], stride, width);
        if (row + 1 < rows)
        {
            ref float first = ref MemoryMarshal.GetReference(input[(row * width)..]);
            ref float second = ref MemoryMarshal.GetReference(input[((row + 1) * width)..]);
            ref ushort block = ref MemoryMarshal.GetReference(tile);
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
            for (nuint k = 0; k < (nuint)width; k += 8)
            {
                var x = Vector256.LoadUnsafe(ref first, k);
                var y = Vector256.LoadUnsafe(ref second, k);
                var w0 = Expand<T>(Vector128.LoadUnsafe(ref block, k * 4));
                var w1 = Expand<T>(Vector128.LoadUnsafe(ref block, k * 4 + 8));
                a0 = Fma.MultiplyAdd(w0, x, a0);
                b0 = Fma.MultiplyAdd(w0, y, b0);
                a1 = Fma.MultiplyAdd(w1, x, a1);
                b1 = Fma.MultiplyAdd(w1, y, b1);
                var w2 = Expand<T>(Vector128.LoadUnsafe(ref block, k * 4 + 16));
                var w3 = Expand<T>(Vector128.LoadUnsafe(ref block, k * 4 + 24));
                a2 = Fma.MultiplyAdd(w2, x, a2);
                b2 = Fma.MultiplyAdd(w2, y, b2);
                a3 = Fma.MultiplyAdd(w3, x, a3);
                b3 = Fma.MultiplyAdd(w3, y, b3);
            }
            int offset = row * stride;
            ref float destination = ref output[offset];
            Sum(a0, a1, a2, a3).StoreUnsafe(ref destination);
            Sum(b0, b1, b2, b3).StoreUnsafe(ref destination, (nuint)stride);
            return;
        }
        if (row < rows)
            ProjectTile<T>(tile, input[(row * width)..], output[(row * stride)..]);
    }

    private static void ProjectThree<T>(ReadOnlySpan<ushort> tile, ReadOnlySpan<float> input,
        Span<float> output, int stride, int width) where T : struct
    {
        ref float first = ref MemoryMarshal.GetReference(input);
        ref float second = ref MemoryMarshal.GetReference(input[width..]);
        ref float third = ref MemoryMarshal.GetReference(input[(2 * width)..]);
        ref ushort block = ref MemoryMarshal.GetReference(tile);
        Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
        Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
        Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
        for (nuint k = 0; k < (nuint)width; k += 8)
        {
            // Twelve sums plus the unpacking masks leave little room for row operands.
            // Let the JIT fold the other two activation loads into each FMA.
            var x = Vector256.LoadUnsafe(ref first, k);
            var w0 = Expand<T>(Vector128.LoadUnsafe(ref block, k * 4));
            a0 = Fma.MultiplyAdd(w0, x, a0);
            b0 = Fma.MultiplyAdd(w0, Vector256.LoadUnsafe(ref second, k), b0);
            c0 = Fma.MultiplyAdd(w0, Vector256.LoadUnsafe(ref third, k), c0);
            var w1 = Expand<T>(Vector128.LoadUnsafe(ref block, k * 4 + 8));
            a1 = Fma.MultiplyAdd(w1, x, a1);
            b1 = Fma.MultiplyAdd(w1, Vector256.LoadUnsafe(ref second, k), b1);
            c1 = Fma.MultiplyAdd(w1, Vector256.LoadUnsafe(ref third, k), c1);
            var w2 = Expand<T>(Vector128.LoadUnsafe(ref block, k * 4 + 16));
            a2 = Fma.MultiplyAdd(w2, x, a2);
            b2 = Fma.MultiplyAdd(w2, Vector256.LoadUnsafe(ref second, k), b2);
            c2 = Fma.MultiplyAdd(w2, Vector256.LoadUnsafe(ref third, k), c2);
            var w3 = Expand<T>(Vector128.LoadUnsafe(ref block, k * 4 + 24));
            a3 = Fma.MultiplyAdd(w3, x, a3);
            b3 = Fma.MultiplyAdd(w3, Vector256.LoadUnsafe(ref second, k), b3);
            c3 = Fma.MultiplyAdd(w3, Vector256.LoadUnsafe(ref third, k), c3);
        }
        ref float destination = ref MemoryMarshal.GetReference(output);
        Sum(a0, a1, a2, a3).StoreUnsafe(ref destination);
        Sum(b0, b1, b2, b3).StoreUnsafe(ref destination, (nuint)stride);
        Sum(c0, c1, c2, c3).StoreUnsafe(ref destination, (nuint)(2 * stride));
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
