using Maomi.LLM.Runtime.Formats.Gguf;
namespace Maomi.LLM.Runtime.Kernels.Scalar;

/// <summary>Native F32 row-major storage. Strides are in elements; rows may have padding.</summary>
public readonly ref struct ReadOnlyMatrixView
{
    public ReadOnlyMatrixView(ReadOnlySpan<float> data, int rows, int columns, int rowStride)
    { MatrixShape.Validate(data.Length, rows, columns, rowStride); Data = data; Rows = rows; Columns = columns; RowStride = rowStride; }
    public ReadOnlySpan<float> Data { get; }
    public int Rows { get; }
    public int Columns { get; }
    public int RowStride { get; }
    public ReadOnlySpan<float> Row(int row) { if ((uint)row >= (uint)Rows) throw new ArgumentOutOfRangeException(nameof(row)); return Columns == 0 ? Data[..0] : Data.Slice(checked(row * RowStride), Columns); }
}
public readonly ref struct MatrixView
{
    public MatrixView(Span<float> data, int rows, int columns, int rowStride)
    { MatrixShape.Validate(data.Length, rows, columns, rowStride); Data = data; Rows = rows; Columns = columns; RowStride = rowStride; }
    public Span<float> Data { get; }
    public int Rows { get; }
    public int Columns { get; }
    public int RowStride { get; }
    public Span<float> Row(int row) { if ((uint)row >= (uint)Rows) throw new ArgumentOutOfRangeException(nameof(row)); return Columns == 0 ? Data[..0] : Data.Slice(checked(row * RowStride), Columns); }
}
public enum WeightEncoding { F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8 }
/// <summary>Little-endian weights [out,in]; GGUF dimensions are [in,out], ne0 contiguous.
/// Quantized rows require complete blocks and byte strides divisible by block bytes.</summary>
public readonly ref struct EncodedMatrixView
{
    public EncodedMatrixView(ReadOnlySpan<byte> data, WeightEncoding encoding, int rows, int columns, int rowStrideBytes)
    {
        if (!GgmlTypeTraits.TryGet((uint)encoding, out GgmlTypeTraits traits) || encoding is not (WeightEncoding.F32 or WeightEncoding.F16 or WeightEncoding.Q4_0 or WeightEncoding.Q8_0)) throw new ArgumentOutOfRangeException(nameof(encoding));
        ArgumentOutOfRangeException.ThrowIfNegative(columns);
        if (columns % (int)traits.BlockElements != 0) throw new ArgumentException("Each contiguous row must contain full quantization blocks.", nameof(columns));
        if (rowStrideBytes < 0 || rowStrideBytes % (int)traits.BlockBytes != 0) throw new ArgumentException("Byte stride must be a multiple of the encoded block size.", nameof(rowStrideBytes));
        int rowBytes = checked(columns / (int)traits.BlockElements * (int)traits.BlockBytes);
        MatrixShape.Validate(data.Length, rows, rowBytes, rowStrideBytes);
        Data = data; Encoding = encoding; Rows = rows; Columns = columns; RowStrideBytes = rowStrideBytes; RowBytes = rowBytes;
    }
    public ReadOnlySpan<byte> Data { get; }
    public WeightEncoding Encoding { get; }
    public int Rows { get; }
    public int Columns { get; }
    public int RowStrideBytes { get; }
    public int RowBytes { get; }
    public ReadOnlySpan<byte> Row(int row) { if ((uint)row >= (uint)Rows) throw new ArgumentOutOfRangeException(nameof(row)); return RowBytes == 0 ? Data[..0] : Data.Slice(checked(row * RowStrideBytes), RowBytes); }
}
internal static class MatrixShape
{
    internal static void Validate(int storage, int rows, int columns, int stride)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows); ArgumentOutOfRangeException.ThrowIfNegative(columns); ArgumentOutOfRangeException.ThrowIfNegative(stride);
        if (stride < columns) throw new ArgumentException("Row stride is shorter than a row.", nameof(stride));
        int required = rows == 0 || columns == 0 ? 0 : checked(checked((rows - 1) * stride) + columns);
        if (storage < required) throw new ArgumentOutOfRangeException(nameof(storage), "Storage is shorter than matrix extent.");
    }
}

