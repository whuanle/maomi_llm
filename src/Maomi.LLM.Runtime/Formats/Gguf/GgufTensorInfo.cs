namespace Maomi.LLM.Runtime.Formats.Gguf;

public sealed class GgufTensorInfo
{
    internal GgufTensorInfo(string name, ulong[] dimensions, uint type, ulong relativeOffset,
        ulong elementCount, ulong? byteLength, ulong directoryOffset, string? sourceDtype = null)
    {
        Name = name;
        Dimensions = System.Array.AsReadOnly(dimensions);
        Type = type;
        RelativeOffset = relativeOffset;
        ElementCount = elementCount;
        ByteLength = byteLength;
        DirectoryOffset = directoryOffset;
        SourceDtype = sourceDtype;
    }

    public string Name { get; }
    /// <summary>Original safetensors dtype, or null for GGUF.</summary>
    public string? SourceDtype { get; }
    // GGML ne[0] is contiguous; these are not reversed into host matrix order.
    public IReadOnlyList<ulong> Dimensions { get; }
    public uint Type { get; }
    public ulong RelativeOffset { get; }
    public ulong ElementCount { get; }
    public ulong? ByteLength { get; }
    public ulong DirectoryOffset { get; }
}
