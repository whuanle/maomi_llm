using System.Buffers.Binary;

namespace Maomi.LLM.RealModel.Tests;

// Test-only oracle helpers. Never add these to the Runtime asset loading API.
internal static class ReferenceArrays
{
    internal const long MaximumArrayBytes = 64 * 1024 * 1024;

    internal static int ValidateShape(string path, string dtype, long[] shape, long bytes)
    {
        int width = dtype switch { "<f4" or "float32_le" => 4, "<i8" => 8,
            _ => throw new InvalidDataException($"Unsupported array dtype '{dtype}': {path}") };
        if (shape is null || shape.Length is < 1 or > 16) throw new InvalidDataException($"Invalid array shape rank: {path}");
        try
        {
            long elements = 1;
            foreach (long dimension in shape)
            {
                if (dimension <= 0) throw new InvalidDataException($"Invalid array shape dimension: {path}");
                elements = checked(elements * dimension);
            }
            long expectedBytes = checked(elements * width);
            if (expectedBytes != bytes || expectedBytes > MaximumArrayBytes || elements > int.MaxValue)
                throw new InvalidDataException($"Array shape/byte limit mismatch: {path}; shape bytes={expectedBytes}, manifest bytes={bytes}");
            return (int)elements;
        }
        catch (OverflowException ex) { throw new InvalidDataException($"Array shape product overflow: {path}", ex); }
    }

    internal static float[] ReadF32(string path, int expectedElements, string sha256)
    {
        using var stream = OpenVerified(path, expectedElements, 4, sha256);
        var result = new float[expectedElements];
        byte[] chunk = new byte[65536];
        for (int index = 0; index < expectedElements;)
        {
            int elements = Math.Min(chunk.Length / 4, expectedElements - index);
            stream.ReadExactly(chunk.AsSpan(0, elements * 4));
            for (int i = 0; i < elements; ++i)
                result[index + i] = BinaryPrimitives.ReadSingleLittleEndian(chunk.AsSpan(i * 4, 4));
            index += elements;
        }
        return result;
    }

    internal static long[] ReadInt64(string path, int expectedElements, string sha256)
    {
        using var stream = OpenVerified(path, expectedElements, 8, sha256);
        var result = new long[expectedElements];
        byte[] chunk = new byte[65536];
        for (int index = 0; index < expectedElements;)
        {
            int elements = Math.Min(chunk.Length / 8, expectedElements - index);
            stream.ReadExactly(chunk.AsSpan(0, elements * 8));
            for (int i = 0; i < elements; ++i)
                result[index + i] = BinaryPrimitives.ReadInt64LittleEndian(chunk.AsSpan(i * 8, 8));
            index += elements;
        }
        return result;
    }

    private static FileStream OpenVerified(string path, int elements, int width, string sha256)
    {
        long bytes = (long)elements * width;
        if (elements < 0 || bytes > MaximumArrayBytes)
            throw new InvalidDataException($"Array element/byte limit: {path}");
        var stream = RealAssetContext.OpenRead(path);
        try { RealAssetContext.Verify(stream, path, bytes, sha256); return stream; }
        catch { stream.Dispose(); throw; }
    }
}
