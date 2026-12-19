using System.Buffers.Binary;

namespace Maomi.LLM.Runtime.Formats.Gguf;

public static class GgufReader
{
    /// <summary>Reads GGUF from absolute stream offset zero. Leaves the caller's stream open.
    /// Weight payload is validated by range only, never allocated or read. Stream position is unspecified on return/failure.</summary>
    public static GgufDocument Read(Stream stream, GgufReadLimits? limits = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead || !stream.CanSeek)
            throw new ArgumentException("GGUF requires a readable, seekable stream.", nameof(stream));
        limits ??= new();
        limits.Validate();
        cancellationToken.ThrowIfCancellationRequested();
        GgufReadContext context = new(stream, limits, cancellationToken);
        try
        {
            context.Length = checked((ulong)stream.Length);
            stream.Seek(0, SeekOrigin.Begin);
            return ReadDocument(context);
        }
        catch (IOException exception)
        {
            throw new EngineException(EngineError.IoError, "I/O failure reading GGUF.", context.ObjectName, context.Position, exception);
        }
        catch (UnauthorizedAccessException exception)
        {
            throw new EngineException(EngineError.IoError, "Access denied reading GGUF.", context.ObjectName, context.Position, exception);
        }
        catch (OverflowException exception)
        {
            throw new EngineException(EngineError.InvalidFormat, "GGUF arithmetic overflow.", context.ObjectName, context.Position, exception);
        }
    }

    private static GgufDocument ReadDocument(GgufReadContext context)
    {
        context.Charge(1024); // Context, document, collection/array headers and bounded fixed scratch.
        Span<byte> magic = stackalloc byte[4];
        context.Read(magic);
        if (magic.SequenceEqual("FUGG"u8)) throw context.Error(EngineError.UnsupportedEndian, "Big-endian GGUF is unsupported.", 0);
        if (!magic.SequenceEqual("GGUF"u8)) throw context.Error(EngineError.InvalidFormat, "Invalid GGUF magic.", 0);
        uint version = context.U32();
        if (version == BinaryPrimitives.ReverseEndianness(3U))
            throw context.Error(EngineError.UnsupportedEndian, "Big-endian GGUF numeric fields are unsupported.", 4);
        if (version != 3) throw context.Error(EngineError.UnsupportedVersion, "Only GGUF v3 is supported.", 4);
        context.ObjectName = "tensor_count";
        ulong tensorCount = context.U64();
        if (tensorCount > (ulong)context.Limits.MaxTensorCount)
            throw context.Error(EngineError.LimitExceeded, "Tensor count exceeds policy.", 8);
        context.ObjectName = "metadata_count";
        ulong metadataCount = context.U64();
        if (metadataCount > (ulong)context.Limits.MaxMetadataCount)
            throw context.Error(EngineError.LimitExceeded, "Metadata count exceeds policy.", 16);
        // Covers dictionary capacity, entry storage, tensor objects/dims/wrappers, hash set,
        // range-sort scratch and an issue per tensor (including worst-case issue message).
        context.Charge(checked(metadataCount * 256 + tensorCount * 512));
        Dictionary<string, GgufValue> metadata = new(checked((int)metadataCount), StringComparer.Ordinal);
        uint alignment = 32;
        for (ulong i = 0; i < metadataCount; i++)
        {
            context.ObjectName = "metadata key";
            string name = context.String(65535);
            context.ObjectName = name.Length == 0 ? "metadata key" : name;
            if (!ValidKey(name) || metadata.ContainsKey(name))
                throw context.Error(EngineError.InvalidFormat, "Invalid or duplicate metadata key.");
            GgufValue value = GgufValueReader.Read(context, GgufValueReader.ReadType(context));
            metadata.Add(name, value);
            if (name == "general.alignment")
            {
                if (value.Type != GgufValueType.UInt32 || (uint)value.Value == 0 || (uint)value.Value % 8 != 0)
                    throw context.Error(EngineError.InvalidFormat, "Alignment must be UINT32 and a positive multiple of eight.");
                alignment = (uint)value.Value;
                if (alignment > context.Limits.MaxAlignment)
                    throw context.Error(EngineError.LimitExceeded, "Alignment exceeds policy.");
            }
            if (name == "general.architecture" && (value.Type != GgufValueType.String || !ValidArchitecture((string)value.Value)))
                throw context.Error(EngineError.InvalidFormat, "Architecture must be a string matching [a-z0-9]+.");
            if (name.StartsWith("split.", StringComparison.Ordinal))
                throw context.Error(EngineError.UnsupportedSplitModel, "Split model markers are outside single-file support policy.");
        }

        GgufTensorInfo[] tensors = new GgufTensorInfo[checked((int)tensorCount)];
        HashSet<string> names = new(checked((int)tensorCount), StringComparer.Ordinal);
        GgufIssue[]? issueStorage = null;
        int issueCount = 0;
        ulong knownBytes = 0;
        for (int i = 0; i < tensors.Length; i++)
        {
            context.CheckCancellation();
            context.ObjectName = "tensor name";
            ulong directoryOffset = context.Position;
            string name = context.String(64);
            context.ObjectName = name.Length == 0 ? "tensor name" : name;
            if (name.Length == 0 || !names.Add(name)) throw context.Error(EngineError.InvalidFormat, "Empty or duplicate tensor name.");
            uint dimensionCount = context.U32();
            if (dimensionCount is < 1 or > 4) throw context.Error(EngineError.InvalidFormat, "Tensor dimensions must be 1..4.");
            ulong[] dimensions = new ulong[checked((int)dimensionCount)];
            ulong elements = 1;
            for (int d = 0; d < dimensions.Length; d++)
            {
                ulong size = context.U64();
                if (size == 0) throw context.Error(EngineError.InvalidFormat, "Tensor dimensions must be positive.");
                elements = checked(elements * size);
                dimensions[d] = size;
            }
            ulong typeOffset = context.Position;
            uint type = context.U32();
            ulong offset = context.U64();
            if (offset % alignment != 0) throw context.Error(EngineError.InvalidFormat, "Tensor relative offset is not aligned.");
            ulong? bytes = null;
            if (GgmlTypeTraits.TryGet(type, out GgmlTypeTraits traits))
            {
                if (dimensions[0] % traits.BlockElements != 0)
                    throw context.Error(EngineError.InvalidFormat, "Quantized contiguous row is not divisible by block size.");
                bytes = checked(elements / traits.BlockElements * traits.BlockBytes);
                knownBytes = checked(knownBytes + bytes.Value);
            }
            else (issueStorage ??= new GgufIssue[tensors.Length])[issueCount++] = new(EngineError.UnsupportedTensorType, name, typeOffset,
                "Tensor layout is unknown; its full range and total weights cannot be proven.");
            tensors[i] = new(name, dimensions, type, offset, elements, bytes, directoryOffset);
        }
        context.ObjectName = "data";
        ulong dataOffset = checked(context.Position + (alignment - context.Position % alignment) % alignment);
        if (dataOffset > context.Length) throw context.Error(EngineError.TruncatedFile, "Data alignment padding is truncated.");
        GgufTensorInfo? previousRange = null;
        bool rangesOrdered = true;
        int rangeCount = 0;
        foreach (GgufTensorInfo tensor in tensors)
        {
            context.CheckCancellation();
            context.ObjectName = tensor.Name;
            ulong start = checked(dataOffset + tensor.RelativeOffset);
            // Even unknown layouts must have a representable start within the file.
            ulong end = checked(start + (tensor.ByteLength ?? 0));
            if (end > context.Length) throw context.Error(EngineError.TruncatedFile, "Tensor range extends beyond file.", tensor.DirectoryOffset);
            if (!tensor.ByteLength.HasValue) continue;
            if (rangesOrdered && previousRange is not null)
            {
                if (tensor.RelativeOffset < previousRange.RelativeOffset) rangesOrdered = false;
                else if (checked(previousRange.ByteLength!.Value + previousRange.RelativeOffset) > tensor.RelativeOffset)
                {
                    context.ObjectName = tensor.Name;
                    throw context.Error(EngineError.InvalidFormat, "Tensor data ranges overlap.", tensor.DirectoryOffset);
                }
            }
            previousRange = tensor;
            rangeCount++;
        }
        if (!rangesOrdered)
        {
            GgufTensorInfo[] ranges = new GgufTensorInfo[rangeCount];
            rangeCount = 0;
            foreach (GgufTensorInfo tensor in tensors)
                if (tensor.ByteLength.HasValue) ranges[rangeCount++] = tensor;
            System.Array.Sort(ranges, TensorOffsetComparer.Instance);
            for (int i = 1; i < ranges.Length; i++)
            {
                context.CheckCancellation();
                GgufTensorInfo previous = ranges[i - 1], current = ranges[i];
                if (checked(previous.RelativeOffset + previous.ByteLength!.Value) > current.RelativeOffset)
                {
                    context.ObjectName = current.Name;
                    throw context.Error(EngineError.InvalidFormat, "Tensor data ranges overlap.", current.DirectoryOffset);
                }
            }
        }
        GgufIssue[] issues = issueStorage is null ? [] : issueCount == issueStorage.Length
            ? issueStorage : issueStorage[..issueCount];
        context.CheckCancellation();
        return new(metadata, tensors, issues, dataOffset, knownBytes, alignment, context.AccountedBytes);
    }

    private static bool ValidArchitecture(string value)
    {
        if (value.Length == 0) return false;
        foreach (char c in value) if (!(c is >= 'a' and <= 'z' or >= '0' and <= '9')) return false;
        return true;
    }

    private static bool ValidKey(string value)
    {
        // lower_snake_case segments: ASCII lowercase/digit words, joined by single
        // underscores, separated by dots. Digits (including leading digits) are allowed.
        bool needsWord = true;
        foreach (char c in value)
        {
            if (c is >= 'a' and <= 'z' or >= '0' and <= '9') needsWord = false;
            else if ((c == '.' || c == '_') && !needsWord) needsWord = true;
            else return false;
        }
        return !needsWord;
    }

    private sealed class TensorOffsetComparer : IComparer<GgufTensorInfo>
    {
        internal static readonly TensorOffsetComparer Instance = new();
        public int Compare(GgufTensorInfo? x, GgufTensorInfo? y) => x!.RelativeOffset.CompareTo(y!.RelativeOffset);
    }
}
