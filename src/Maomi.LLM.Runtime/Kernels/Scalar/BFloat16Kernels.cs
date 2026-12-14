using System.Buffers.Binary;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Kernels.Scalar;

/// <summary>Exact BF16-to-F32 expansion of bounded caller-owned tiles. Weights stay mapped.</summary>
public static class BFloat16Kernels
{
    public static void Decode(ReadOnlySpan<byte> bytes, Span<float> output, CancellationToken token = default)
    {
        if (bytes.Length != checked(output.Length * 2)) throw new ArgumentException("BF16 extent mismatch.");
        for (int i = 0; i < output.Length; i++)
        {
            if ((i & 255) == 0) token.ThrowIfCancellationRequested();
            output[i] = BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(bytes.Slice(i * 2, 2)) << 16);
        }
        token.ThrowIfCancellationRequested();
    }
    public static void Gemm(CpuKernelDispatch kernels, ReadOnlySpan<byte> weights, ReadOnlyMatrixView input, MatrixView output,
        Span<float> scratch, CancellationToken token = default)
    {
        int width = input.Columns, columns = output.Columns;
        if (width <= 0 || output.Rows != input.Rows || weights.Length != checked(width * columns * 2) || scratch.Length < width ||
            input.Data.Overlaps(output.Data) || input.Data.Overlaps(scratch) || output.Data.Overlaps(scratch)) throw new ArgumentException("Invalid BF16 projection buffers.");
        token.ThrowIfCancellationRequested();
        if (input.Rows == 0 || columns == 0) return;
        int tile = Math.Min(columns, scratch.Length / width);
        for (int at = 0; at < columns; at += tile)
        {
            token.ThrowIfCancellationRequested(); int count = Math.Min(tile, columns - at);
            var decoded = scratch[..checked(count * width)];
            CpuWeightTiles.DecodeBFloat16(kernels, weights.Slice(at * width * 2, decoded.Length * 2), decoded, token);
            kernels.Gemm(new ReadOnlyMatrixView(decoded, count, width, width), input,
                new MatrixView(output.Data[at..], output.Rows, count, output.RowStride), token);
        }
    }
}
