using System.Buffers;
using System.Buffers.Binary;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Formats.Safetensors;

/// <summary>Native safetensors directory reader. Does not read or copy weight payloads.</summary>
public static class SafetensorsReader
{
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);

    /// <summary>Returns the runtime's immutable tensor directory (legacy GgufDocument type).
    /// FileFormat records the actual container; dimensions are normalized to contiguous-first order.
    /// Scalar and zero-sized tensors retain their rank and dimensions. The caller owns the stream.</summary>
    public static GgufDocument Read(Stream stream, SafetensorsReadLimits? limits = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead || !stream.CanSeek) throw new ArgumentException("Safetensors requires a readable, seekable stream.", nameof(stream));
        limits ??= new(); limits.Validate();
        ulong position = 0;
        byte[]? headerBuffer = null;
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            stream.Seek(0, SeekOrigin.Begin);
            Span<byte> prefix = stackalloc byte[8];
            ReadExact(stream, prefix, ref position, cancellationToken);
            ulong headerLength = BinaryPrimitives.ReadUInt64LittleEndian(prefix);
            if (headerLength > (ulong)limits.MaxHeaderBytes) throw Error(EngineError.LimitExceeded, "Header exceeds policy.");
            if (headerLength < 2) throw Error(EngineError.InvalidFormat, "Header must contain a JSON object.");
            ulong dataOffset = checked(8 + headerLength);
            if (dataOffset > (ulong)stream.Length) throw Error(EngineError.TruncatedFile, "Header is truncated.");
            int headerBytes = (int)headerLength;
            headerBuffer = ArrayPool<byte>.Shared.Rent(headerBytes);
            Span<byte> header = headerBuffer.AsSpan(0, headerBytes);
            ReadExact(stream, header, ref position, cancellationToken);
            if (header[0] != (byte)'{') throw Error(EngineError.InvalidFormat, "Header must begin with '{'.");
            using JsonDocument json = JsonDocument.Parse(headerBuffer.AsMemory(0, headerBytes), new JsonDocumentOptions { MaxDepth = 8 });
            var root = json.RootElement;
            if (root.ValueKind != JsonValueKind.Object) throw Error(EngineError.InvalidFormat, "Header must be an object.");
            Dictionary<string, GgufValue> metadata = new(StringComparer.Ordinal);
            int headerEntries = root.GetPropertyCount();
            int expectedTensors = Math.Min(limits.MaxTensorCount, headerEntries);
            int expectedNames = (int)Math.Min((long)limits.MaxTensorCount + 1, headerEntries);
            List<GgufTensorInfo> tensors = new(expectedTensors);
            HashSet<string> names = new(expectedNames, StringComparer.Ordinal);
            foreach (var entry in root.EnumerateObject())
            {
                cancellationToken.ThrowIfCancellationRequested();
                string name = entry.Name;
                CheckString(name, limits);
                if (!names.Add(name)) throw Error(EngineError.InvalidFormat, "Duplicate header key.", name);
                if (name == "__metadata__")
                {
                    if (entry.Value.ValueKind != JsonValueKind.Object) throw Error(EngineError.InvalidFormat, "Metadata must be a string dictionary.");
                    foreach (var row in entry.Value.EnumerateObject())
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        if (metadata.Count >= limits.MaxMetadataCount) throw Error(EngineError.LimitExceeded, "Metadata count exceeds policy.");
                        string key = row.Name;
                        CheckString(key, limits);
                        if (row.Value.ValueKind != JsonValueKind.String) throw Error(EngineError.InvalidFormat, "Metadata values must be strings.", key);
                        string value = row.Value.GetString()!; CheckString(value, limits);
                        if (!metadata.TryAdd(key, new(GgufValueType.String, value))) throw Error(EngineError.InvalidFormat, "Duplicate metadata key.", key);
                    }
                    continue;
                }
                if (tensors.Count >= limits.MaxTensorCount) throw Error(EngineError.LimitExceeded, "Tensor count exceeds policy.");
                if (name.Length == 0 || entry.Value.ValueKind != JsonValueKind.Object) throw Error(EngineError.InvalidFormat, "Invalid tensor record.", name);
                bool hasDtype = false, hasShape = false, hasOffsets = false;
                JsonElement dtypeField = default, shape = default, offsets = default;
                foreach (var field in entry.Value.EnumerateObject())
                {
                    string fieldName = field.Name;
                    switch (fieldName)
                    {
                        case "dtype":
                            if (hasDtype) throw Error(EngineError.InvalidFormat, "Duplicate tensor field.", name);
                            hasDtype = true; dtypeField = field.Value; break;
                        case "shape":
                            if (hasShape) throw Error(EngineError.InvalidFormat, "Duplicate tensor field.", name);
                            hasShape = true; shape = field.Value; break;
                        case "data_offsets":
                            if (hasOffsets) throw Error(EngineError.InvalidFormat, "Duplicate tensor field.", name);
                            hasOffsets = true; offsets = field.Value; break;
                        default: throw Error(EngineError.InvalidFormat, "Unknown tensor field.", name);
                    }
                }
                if (!hasDtype || !hasShape || !hasOffsets) throw Error(EngineError.InvalidFormat, "Tensor requires dtype, shape and data_offsets.", name);
                if (dtypeField.ValueKind != JsonValueKind.String) throw Error(EngineError.InvalidFormat, "Invalid dtype.", name);
                string dtype = dtypeField.GetString()!;
                (uint type, ulong width) = Dtype(dtype);
                if (shape.ValueKind != JsonValueKind.Array) throw Error(EngineError.InvalidFormat, "Shape must be an array.", name);
                if (shape.GetArrayLength() > limits.MaxRank) throw Error(EngineError.LimitExceeded, "Tensor rank exceeds policy.", name);
                ulong[] dimensions = new ulong[shape.GetArrayLength()];
                bool empty = false;
                for (int i = 0; i < dimensions.Length; i++)
                {
                    ulong dimension = Unsigned(shape[i]);
                    dimensions[dimensions.Length - 1 - i] = dimension;
                    if (dimension == 0) empty = true;
                }
                ulong elements = empty ? 0UL : 1UL;
                if (!empty) foreach (ulong dimension in dimensions) elements = checked(elements * dimension);
                if (offsets.ValueKind != JsonValueKind.Array || offsets.GetArrayLength() != 2) throw Error(EngineError.InvalidFormat, "Offsets require exactly two integers.", name);
                ulong start = Unsigned(offsets[0]), end = Unsigned(offsets[1]);
                ulong bytes = checked(elements * width);
                if (end < start || end - start != bytes) throw Error(EngineError.InvalidFormat, "Shape, dtype and data range disagree.", name);
                if (end > (ulong)stream.Length - dataOffset) throw Error(EngineError.TruncatedFile, "Tensor extends beyond file.", name);
                tensors.Add(new(name, dimensions, type, start, elements, bytes, 8, dtype));
            }
            GgufTensorInfo[] directory = tensors.ToArray();
            GgufTensorInfo[] sorted = directory;
            for (int i = 1; i < directory.Length; i++)
            {
                if (CompareRanges(directory[i - 1], directory[i]) <= 0) continue;
                sorted = (GgufTensorInfo[])directory.Clone();
                Array.Sort(sorted, CompareRanges);
                break;
            }
            ulong cursor = 0;
            foreach (var tensor in sorted)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (tensor.RelativeOffset != cursor) throw Error(EngineError.InvalidFormat, "Tensor ranges overlap or leave a hole.", tensor.Name);
                cursor = checked(cursor + tensor.ByteLength!.Value);
            }
            if (cursor != (ulong)stream.Length - dataOffset) throw Error(EngineError.InvalidFormat, "Unindexed trailing payload bytes.");
            cancellationToken.ThrowIfCancellationRequested();
            return new(metadata, directory, [], dataOffset, cursor, 1,
                checked(headerLength * 32 + (ulong)tensors.Count * 1024 + 1024), ModelFileFormat.Safetensors);
        }
        catch (Exception error) when (error is JsonException or DecoderFallbackException or OverflowException or InvalidOperationException)
        { throw new EngineException(EngineError.InvalidFormat, "Invalid safetensors header or arithmetic.", "header", position, error); }
        catch (IOException error) { throw new EngineException(EngineError.IoError, "I/O failure reading safetensors.", "file", position, error); }
        catch (UnauthorizedAccessException error) { throw new EngineException(EngineError.IoError, "Access denied reading safetensors.", "file", position, error); }
        finally
        {
            if (headerBuffer is not null) ArrayPool<byte>.Shared.Return(headerBuffer);
        }
    }

    private static ulong Unsigned(JsonElement element) => element.ValueKind == JsonValueKind.Number && element.TryGetUInt64(out ulong value)
        ? value : throw Error(EngineError.InvalidFormat, "Dimensions and offsets must be unsigned integers.");
    private static int CompareRanges(GgufTensorInfo left, GgufTensorInfo right)
    {
        int offset = left.RelativeOffset.CompareTo(right.RelativeOffset);
        return offset != 0 ? offset : left.ByteLength.GetValueOrDefault().CompareTo(right.ByteLength.GetValueOrDefault());
    }
    private static void CheckString(string value, SafetensorsReadLimits limits)
    { if (StrictUtf8.GetByteCount(value) > limits.MaxStringBytes) throw Error(EngineError.LimitExceeded, "String exceeds policy."); }
    private static EngineException Error(EngineError code, string message, string name = "header") => new(code, message, name, 8);
    private static void ReadExact(Stream stream, Span<byte> destination, ref ulong position, CancellationToken ct)
    {
        int read = 0;
        while (read < destination.Length)
        {
            ct.ThrowIfCancellationRequested();
            int count = stream.Read(destination[read..]);
            if (count == 0) throw new EngineException(EngineError.TruncatedFile, "Safetensors header is truncated.", "header", position);
            read += count; position += (ulong)count;
        }
        ct.ThrowIfCancellationRequested();
    }
    // GGML-compatible encodings retain their stable IDs. Other byte layouts have private IDs
    // outside GGML's range and cannot accidentally dispatch to a supported float kernel.
    private static (uint, ulong) Dtype(string dtype) => dtype switch
    {
        "F32" => (0,4), "F16" => (1,2), "I8" => (24,1), "I32" => (26,4),
        "BF16" => (0x10000,2), "F64" => (0x10001,8), "I64" => (0x10002,8),
        "BOOL" => (0x10003,1), "U8" => (0x10004,1), "I16" => (0x10005,2),
        "U16" => (0x10006,2), "U32" => (0x10007,4), "U64" => (0x10008,8),
        "F8_E4M3" => (0x10009,1), "F8_E5M2" => (0x1000a,1), "F8_E8M0" => (0x1000b,1),
        _ => throw Error(EngineError.UnsupportedTensorType, "Safetensors dtype is not supported.", dtype),
    };
}
