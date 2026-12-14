using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Kernels.X86;

/// <summary>Prepared AVX2/FMA arithmetic. All vector loads cover checked complete vectors; tails use scalar reads.
/// Stack payload: native GEMM 576 bytes, encoded GEMM 704 bytes. No packs or heap scratch.</summary>
public static class Avx2FloatKernels
{
    public static float Dot(ReadOnlySpan<float> left, ReadOnlySpan<float> right, bool useFma = false)
    {
        if (left.Length != right.Length) throw new ArgumentException("Dot length mismatch.");
        Vector256<float> sum = Vector256<float>.Zero; int k = 0;
        ref float a = ref MemoryMarshal.GetReference(left), b = ref MemoryMarshal.GetReference(right);
        if (useFma)
            for (; k <= left.Length - 8; k += 8) sum = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref a, (nuint)k), Vector256.LoadUnsafe(ref b, (nuint)k), sum);
        else
            for (; k <= left.Length - 8; k += 8) sum = Avx.Add(sum, Avx.Multiply(Vector256.LoadUnsafe(ref a, (nuint)k), Vector256.LoadUnsafe(ref b, (nuint)k)));
        float result = Horizontal(sum);
        for (; k < left.Length; k++) result += left[k] * right[k];
        return result;
    }
    public static void Gemv(ReadOnlyMatrixView weights, ReadOnlySpan<float> input, Span<float> output, bool useFma = false, CancellationToken cancellationToken = default)
    {
        Validate(weights, input, output); cancellationToken.ThrowIfCancellationRequested();
        for (int r = 0; r < weights.Rows; r++) { cancellationToken.ThrowIfCancellationRequested(); output[r] = Dot(weights.Row(r), input, useFma); }
    }
    public static void Gemv(EncodedMatrixView weights, ReadOnlySpan<float> input, Span<float> output, bool useFma = false, CancellationToken cancellationToken = default)
    {
        if (input.Length != weights.Columns || output.Length != weights.Rows) throw new ArgumentException("GEMV shape mismatch.");
        Alias(weights.Data, input, output); cancellationToken.ThrowIfCancellationRequested(); Span<float> decoded = stackalloc float[32];
        for (int row = 0; row < weights.Rows; row++)
        {
            cancellationToken.ThrowIfCancellationRequested(); float sum = 0; ReadOnlySpan<byte> encodedRow = weights.Row(row);
            for (int k = 0; k < weights.Columns; k += Math.Min(32, weights.Columns - k))
            { int n = Math.Min(32, weights.Columns - k); var block = Avx2WeightDecoder.Decode(encodedRow, weights.Encoding, k, decoded[..n]); sum += Dot(block, input.Slice(k, n), useFma); }
            output[row] = sum;
        }
    }
    /// <summary>4x4 output tiles, 32-wide K tiles; vectors accumulate over the entire K dimension.</summary>
    public static void Gemm(ReadOnlyMatrixView weights, ReadOnlyMatrixView activation, MatrixView destination, bool useFma = false, CancellationToken cancellationToken = default)
    {
        ValidateGemm(weights.Rows, weights.Columns, activation, destination);
        if (weights.Data.Overlaps(destination.Data) || activation.Data.Overlaps(destination.Data)) throw new ArgumentException("Output must not alias input storage.");
        cancellationToken.ThrowIfCancellationRequested();
        Span<Vector256<float>> sums = stackalloc Vector256<float>[16]; Span<float> tails = stackalloc float[16];
        for (int b = 0; b < activation.Rows; b += Math.Min(4, activation.Rows - b)) for (int o = 0; o < weights.Rows; o += Math.Min(4, weights.Rows - o))
        {
            cancellationToken.ThrowIfCancellationRequested(); sums.Clear(); tails.Clear(); int nb = Math.Min(4, activation.Rows - b), no = Math.Min(4, weights.Rows - o);
            for (int start = 0; start < weights.Columns; start += Math.Min(32, weights.Columns - start))
            {
                int n = Math.Min(32, weights.Columns - start);
                for (int j = 0; j < no; j++) Accumulate(weights.Row(o + j).Slice(start, n), activation, b, nb, j, start, sums, tails, useFma);
            }
            Store(destination, b, o, nb, no, sums, tails);
        }
    }
    /// <summary>Each encoded 32-element block is decoded once per output tile and reused across four batch rows.</summary>
    public static void Gemm(EncodedMatrixView weights, ReadOnlyMatrixView activation, MatrixView destination, bool useFma = false, CancellationToken cancellationToken = default)
    {
        ValidateGemm(weights.Rows, weights.Columns, activation, destination); Alias(weights.Data, activation.Data, destination.Data); cancellationToken.ThrowIfCancellationRequested();
        Span<float> decoded = stackalloc float[32]; Span<Vector256<float>> sums = stackalloc Vector256<float>[16]; Span<float> tails = stackalloc float[16];
        for (int b = 0; b < activation.Rows; b += Math.Min(4, activation.Rows - b)) for (int o = 0; o < weights.Rows; o += Math.Min(4, weights.Rows - o))
        {
            cancellationToken.ThrowIfCancellationRequested(); sums.Clear(); tails.Clear(); int nb = Math.Min(4, activation.Rows - b), no = Math.Min(4, weights.Rows - o);
            for (int start = 0; start < weights.Columns; start += Math.Min(32, weights.Columns - start))
            {
                int n = Math.Min(32, weights.Columns - start);
                for (int j = 0; j < no; j++) { var block = Avx2WeightDecoder.Decode(weights.Row(o + j), weights.Encoding, start, decoded[..n]); Accumulate(block, activation, b, nb, j, start, sums, tails, useFma); }
            }
            Store(destination, b, o, nb, no, sums, tails);
        }
    }
    private static void Accumulate(ReadOnlySpan<float> row, ReadOnlyMatrixView activation, int b, int nb, int j, int start, Span<Vector256<float>> sums, Span<float> tails, bool useFma)
    {
        int k = 0; ref float weight = ref MemoryMarshal.GetReference(row);
        if (nb == 4)
        {
            // Reuse the four activation rows, keeping the original per-lane K order.
            ref float a0 = ref MemoryMarshal.GetReference(activation.Row(b));
            ref float a1 = ref MemoryMarshal.GetReference(activation.Row(b + 1));
            ref float a2 = ref MemoryMarshal.GetReference(activation.Row(b + 2));
            ref float a3 = ref MemoryMarshal.GetReference(activation.Row(b + 3));
            var s0 = sums[j]; var s1 = sums[4 + j]; var s2 = sums[8 + j]; var s3 = sums[12 + j];
            if (useFma)
                for (; k <= row.Length - 8; k += 8)
                {
                    var w = Vector256.LoadUnsafe(ref weight, (nuint)k); nuint offset = (nuint)(start + k);
                    s0 = Fma.MultiplyAdd(w, Vector256.LoadUnsafe(ref a0, offset), s0);
                    s1 = Fma.MultiplyAdd(w, Vector256.LoadUnsafe(ref a1, offset), s1);
                    s2 = Fma.MultiplyAdd(w, Vector256.LoadUnsafe(ref a2, offset), s2);
                    s3 = Fma.MultiplyAdd(w, Vector256.LoadUnsafe(ref a3, offset), s3);
                }
            else
                for (; k <= row.Length - 8; k += 8)
                {
                    var w = Vector256.LoadUnsafe(ref weight, (nuint)k); nuint offset = (nuint)(start + k);
                    s0 = Avx.Add(s0, Avx.Multiply(w, Vector256.LoadUnsafe(ref a0, offset)));
                    s1 = Avx.Add(s1, Avx.Multiply(w, Vector256.LoadUnsafe(ref a1, offset)));
                    s2 = Avx.Add(s2, Avx.Multiply(w, Vector256.LoadUnsafe(ref a2, offset)));
                    s3 = Avx.Add(s3, Avx.Multiply(w, Vector256.LoadUnsafe(ref a3, offset)));
                }
            sums[j] = s0; sums[4 + j] = s1; sums[8 + j] = s2; sums[12 + j] = s3;
            for (; k < row.Length; k++) for (int i = 0; i < nb; i++) tails[i * 4 + j] += row[k] * activation.Row(b + i)[start + k];
            return;
        }
        // Select FMA once per block; never probe ISA in arithmetic loops.
        if (useFma)
            for (; k <= row.Length - 8; k += 8) { var w = Vector256.LoadUnsafe(ref weight, (nuint)k); for (int i = 0; i < nb; i++) { ref float a = ref MemoryMarshal.GetReference(activation.Row(b + i)); int index = i * 4 + j; sums[index] = Fma.MultiplyAdd(w, Vector256.LoadUnsafe(ref a, (nuint)(start + k)), sums[index]); } }
        else
            for (; k <= row.Length - 8; k += 8) { var w = Vector256.LoadUnsafe(ref weight, (nuint)k); for (int i = 0; i < nb; i++) { ref float a = ref MemoryMarshal.GetReference(activation.Row(b + i)); int index = i * 4 + j; sums[index] = Avx.Add(sums[index], Avx.Multiply(w, Vector256.LoadUnsafe(ref a, (nuint)(start + k)))); } }
        for (; k < row.Length; k++) for (int i = 0; i < nb; i++) tails[i * 4 + j] += row[k] * activation.Row(b + i)[start + k];
    }
    private static void Store(MatrixView destination, int b, int o, int nb, int no, ReadOnlySpan<Vector256<float>> sums, ReadOnlySpan<float> tails)
    { for (int i = 0; i < nb; i++) for (int j = 0; j < no; j++) destination.Row(b + i)[o + j] = Horizontal(sums[i * 4 + j]) + tails[i * 4 + j]; }
    private static float Horizontal(Vector256<float> sum) { float value = 0; for (int i = 0; i < 8; i++) value += sum.GetElement(i); return value; }
    private static void Validate(ReadOnlyMatrixView weights, ReadOnlySpan<float> input, Span<float> output)
    { if (input.Length != weights.Columns || output.Length != weights.Rows) throw new ArgumentException("GEMV shape mismatch."); if (weights.Data.Overlaps(output) || input.Overlaps(output)) throw new ArgumentException("Output must not alias input storage."); }
    private static void ValidateGemm(int rows, int columns, ReadOnlyMatrixView activation, MatrixView destination)
    { if (activation.Columns != columns || destination.Rows != activation.Rows || destination.Columns != rows) throw new ArgumentException("GEMM shape mismatch."); }
    private static void Alias(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output)
    { if (weights.Overlaps(MemoryMarshal.AsBytes(output)) || input.Overlaps(output)) throw new ArgumentException("Output must not alias input storage."); }
}
