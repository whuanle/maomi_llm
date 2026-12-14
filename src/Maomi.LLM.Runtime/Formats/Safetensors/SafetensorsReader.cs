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
            byte[] header = new byte[(int)headerLength];
            ReadExact(stream, header, ref position, cancellationToken);
            if (header[0] != (byte)'{') throw Error(EngineError.InvalidFormat, "Header must begin with '{'.");
            _ = StrictUtf8.GetCharCount(header);
            using JsonDocument json = JsonDocument.Parse(header, new JsonDocumentOptions { MaxDepth = 8 });
            var root = json.RootElement;
            if (root.ValueKind != JsonValueKind.Object) throw Error(EngineError.InvalidFormat, "Header must be an object.");
            Dictionary<string, GgufValue> metadata = new(StringComparer.Ordinal);
            List<GgufTensorInfo> tensors = [];
            HashSet<string> names = new(StringComparer.Ordinal);
            foreach (var entry in root.EnumerateObject())
            {
                cancellationToken.ThrowIfCancellationRequested();
                CheckString(entry.Name, limits);
                if (!names.Add(entry.Name)) throw Error(EngineError.InvalidFormat, "Duplicate header key.", entry.Name);
                if (entry.Name == "__metadata__")
                {
                    if (entry.Value.ValueKind != JsonValueKind.Object) throw Error(EngineError.InvalidFormat, "Metadata must be a string dictionary.");
                    foreach (var row in entry.Value.EnumerateObject())
                    {
                        cancellationToken.ThrowIfCancellationRequested();
                        if (metadata.Count >= limits.MaxMetadataCount) throw Error(EngineError.LimitExceeded, "Metadata count exceeds policy.");
                        CheckString(row.Name, limits);
                        if (row.Value.ValueKind != JsonValueKind.String) throw Error(EngineError.InvalidFormat, "Metadata values must be strings.", row.Name);
                        string value = row.Value.GetString()!; CheckString(value, limits);
                        if (!metadata.TryAdd(row.Name, new(GgufValueType.String, value))) throw Error(EngineError.InvalidFormat, "Duplicate metadata key.", row.Name);
                    }
                    continue;
                }
                if (tensors.Count >= limits.MaxTensorCount) throw Error(EngineError.LimitExceeded, "Tensor count exceeds policy.");
                if (entry.Name.Length == 0 || entry.Value.ValueKind != JsonValueKind.Object) throw Error(EngineError.InvalidFormat, "Invalid tensor record.", entry.Name);
                HashSet<string> fields = new(StringComparer.Ordinal);
                foreach (var field in entry.Value.EnumerateObject())
                    if (field.Name is not ("dtype" or "shape" or "data_offsets") || !fields.Add(field.Name))
                        throw Error(EngineError.InvalidFormat, "Unknown or duplicate tensor field.", entry.Name);
                if (fields.Count != 3) throw Error(EngineError.InvalidFormat, "Tensor requires dtype, shape and data_offsets.", entry.Name);
                var record = entry.Value;
                if (record.GetProperty("dtype").ValueKind != JsonValueKind.String) throw Error(EngineError.InvalidFormat, "Invalid dtype.", entry.Name);
                string dtype = record.GetProperty("dtype").GetString()!;
                (uint type, ulong width) = Dtype(dtype);
                var shape = record.GetProperty("shape");
                if (shape.ValueKind != JsonValueKind.Array) throw Error(EngineError.InvalidFormat, "Shape must be an array.", entry.Name);
                if (shape.GetArrayLength() > limits.MaxRank) throw Error(EngineError.LimitExceeded, "Tensor rank exceeds policy.", entry.Name);
                ulong[] dimensions = new ulong[shape.GetArrayLength()];
                for (int i = 0; i < dimensions.Length; i++) dimensions[dimensions.Length - 1 - i] = Unsigned(shape[i]);
                ulong elements = dimensions.Contains(0UL) ? 0UL : 1UL;
                if (elements != 0) foreach (ulong dimension in dimensions) elements = checked(elements * dimension);
                var offsets = record.GetProperty("data_offsets");
                if (offsets.ValueKind != JsonValueKind.Array || offsets.GetArrayLength() != 2) throw Error(EngineError.InvalidFormat, "Offsets require exactly two integers.", entry.Name);
                ulong start = Unsigned(offsets[0]), end = Unsigned(offsets[1]);
                ulong bytes = checked(elements * width);
                if (end < start || end - start != bytes) throw Error(EngineError.InvalidFormat, "Shape, dtype and data range disagree.", entry.Name);
                if (end > (ulong)stream.Length - dataOffset) throw Error(EngineError.TruncatedFile, "Tensor extends beyond file.", entry.Name);
                tensors.Add(new(entry.Name, dimensions, type, start, elements, bytes, 8, dtype));
            }
            var sorted = tensors.OrderBy(t => t.RelativeOffset).ThenBy(t => t.ByteLength).ToArray();
            ulong cursor = 0;
            foreach (var tensor in sorted)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (tensor.RelativeOffset != cursor) throw Error(EngineError.InvalidFormat, "Tensor ranges overlap or leave a hole.", tensor.Name);
                cursor = checked(cursor + tensor.ByteLength!.Value);
            }
            if (cursor != (ulong)stream.Length - dataOffset) throw Error(EngineError.InvalidFormat, "Unindexed trailing payload bytes.");
            cancellationToken.ThrowIfCancellationRequested();
            return new(metadata, tensors.ToArray(), [], dataOffset, cursor, 1,
                checked(headerLength * 32 + (ulong)tensors.Count * 1024 + 1024), ModelFileFormat.Safetensors);
        }
        catch (Exception error) when (error is JsonException or DecoderFallbackException or OverflowException or InvalidOperationException)
        { throw new EngineException(EngineError.InvalidFormat, "Invalid safetensors header or arithmetic.", "header", position, error); }
        catch (IOException error) { throw new EngineException(EngineError.IoError, "I/O failure reading safetensors.", "file", position, error); }
        catch (UnauthorizedAccessException error) { throw new EngineException(EngineError.IoError, "Access denied reading safetensors.", "file", position, error); }
    }

    private static ulong Unsigned(JsonElement element) => element.ValueKind == JsonValueKind.Number && element.TryGetUInt64(out ulong value)
        ? value : throw Error(EngineError.InvalidFormat, "Dimensions and offsets must be unsigned integers.");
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
