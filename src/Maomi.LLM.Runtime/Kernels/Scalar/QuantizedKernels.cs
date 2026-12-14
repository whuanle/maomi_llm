using System.Buffers.Binary;
using System.Runtime.InteropServices;
namespace Maomi.LLM.Runtime.Kernels.Scalar;

/// <summary>Bounded block decode; never expands a whole weight tensor. Quantization version 2 is validated against gguf 0.19.</summary>
public static class QuantizedKernels
{
    public const uint SupportedQuantizationVersion = 2;
    public static void Gemv(EncodedMatrixView weights, ReadOnlySpan<float> input, Span<float> output, CancellationToken cancellationToken = default)
    {
        if (input.Length != weights.Columns || output.Length != weights.Rows) throw new ArgumentException("GEMV shape mismatch.");
        CheckAlias(weights, input, output); cancellationToken.ThrowIfCancellationRequested(); Span<float> decoded = stackalloc float[32];
        for (int r = 0; r < weights.Rows; r++)
        {
            cancellationToken.ThrowIfCancellationRequested(); float sum = 0;
            for (int k = 0; k < weights.Columns; k += Math.Min(32, weights.Columns - k)) { int count = Math.Min(32, weights.Columns - k); Decode(weights.Row(r), weights.Encoding, k, decoded[..count]); for (int i = 0; i < count; i++) sum += decoded[i] * input[k + i]; }
            output[r] = sum;
        }
    }
    /// <summary>4x4 output tiling reuses each decoded block across up to four activation rows; stack scratch 192 bytes.</summary>
    public static void Gemm(EncodedMatrixView weights, ReadOnlyMatrixView activation, MatrixView destination, CancellationToken cancellationToken = default)
    {
        if (activation.Columns != weights.Columns || destination.Rows != activation.Rows || destination.Columns != weights.Rows) throw new ArgumentException("GEMM shape mismatch.");
        CheckAlias(weights, activation.Data, destination.Data); cancellationToken.ThrowIfCancellationRequested(); if (destination.Rows == 0 || destination.Columns == 0) return;
        Span<float> decoded = stackalloc float[32]; Span<float> sums = stackalloc float[16];
        for (int b = 0; b < activation.Rows; b += Math.Min(4, activation.Rows - b)) for (int o = 0; o < weights.Rows; o += Math.Min(4, weights.Rows - o))
        {
            cancellationToken.ThrowIfCancellationRequested(); sums.Clear(); int nb = Math.Min(4, activation.Rows - b), no = Math.Min(4, weights.Rows - o);
            for (int start = 0; start < weights.Columns; start += Math.Min(32, weights.Columns - start))
            {
                int count = Math.Min(32, weights.Columns - start);
                for (int j = 0; j < no; j++)
                { Decode(weights.Row(o + j), weights.Encoding, start, decoded[..count]); for (int k = 0; k < count; k++) for (int i = 0; i < nb; i++) sums[i * 4 + j] += decoded[k] * activation.Row(b + i)[start + k]; }
            }
            for (int i = 0; i < nb; i++) for (int j = 0; j < no; j++) destination.Row(b + i)[o + j] = sums[i * 4 + j];
        }
    }
    /// <summary>Decodes exactly one Q4_0 or Q8_0 block to 32 floats. No overlapping source and destination permitted.</summary>
    public static void DecodeBlock(ReadOnlySpan<byte> block, WeightEncoding encoding, Span<float> destination)
    {
        int bytes = encoding switch { WeightEncoding.Q4_0 => 18, WeightEncoding.Q8_0 => 34, _ => throw new ArgumentOutOfRangeException(nameof(encoding)) };
        if (block.Length != bytes || destination.Length != 32) throw new ArgumentException("A complete block and exactly 32 output floats are required.");
        if (block.Overlaps(MemoryMarshal.AsBytes(destination))) throw new ArgumentException("Decode source and destination must not alias.");
        Decode(block, encoding, 0, destination);
    }
    private static void CheckAlias(EncodedMatrixView weights, ReadOnlySpan<float> input, Span<float> output)
    { if (weights.Data.Overlaps(MemoryMarshal.AsBytes(output)) || input.Overlaps(output)) throw new ArgumentException("Output must not alias input storage."); }
    public static void Decode(ReadOnlySpan<byte> row, WeightEncoding encoding, int start, Span<float> decoded)
    {
        if (encoding == WeightEncoding.F32) { for (int i = 0; i < decoded.Length; i++) decoded[i] = BinaryPrimitives.ReadSingleLittleEndian(row.Slice((start + i) * 4, 4)); return; }
        if (encoding == WeightEncoding.F16) { for (int i = 0; i < decoded.Length; i++) decoded[i] = (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(row.Slice((start + i) * 2, 2))); return; }
        int bytes = encoding == WeightEncoding.Q8_0 ? 34 : 18; ReadOnlySpan<byte> block = row.Slice(start / 32 * bytes, bytes);
        float scale = (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(block));
        if (encoding == WeightEncoding.Q8_0) { for (int i = 0; i < 32; i++) decoded[i] = scale * unchecked((sbyte)block[2 + i]); }
        else { for (int i = 0; i < 16; i++) { byte packed = block[2 + i]; decoded[i] = scale * ((packed & 15) - 8); decoded[i + 16] = scale * ((packed >> 4) - 8); } }
    }
}

