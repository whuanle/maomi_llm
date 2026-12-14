using System.Collections.ObjectModel;

namespace Maomi.LLM.Runtime.Formats.Gguf;

public sealed record GgufIssue(EngineError Code, string ObjectName, ulong Offset, string Message);

public sealed class GgufDocument
{
    internal GgufDocument(Dictionary<string, GgufValue> metadata, GgufTensorInfo[] tensors,
        GgufIssue[] issues, ulong dataOffset, ulong knownWeightBytes, uint alignment, ulong accountedBytes,
        ModelFileFormat fileFormat = ModelFileFormat.Gguf)
    {
        Metadata = new ReadOnlyDictionary<string, GgufValue>(metadata);
        Tensors = System.Array.AsReadOnly(tensors);
        Issues = System.Array.AsReadOnly(issues);
        DataOffset = dataOffset;
        KnownWeightBytes = knownWeightBytes;
        Alignment = alignment;
        AccountedMetadataBytes = accountedBytes;
        FileFormat = fileFormat;
    }

    public IReadOnlyDictionary<string, GgufValue> Metadata { get; }
    public ModelFileFormat FileFormat { get; }
    public IReadOnlyList<GgufTensorInfo> Tensors { get; }
    public IReadOnlyList<GgufIssue> Issues { get; }
    public ulong DataOffset { get; }
    // Sum of known tensor byte lengths, excluding padding. Null means the full sum is unproven.
    public ulong KnownWeightBytes { get; }
    public ulong? WeightBytes => HasCompleteTensorRanges ? KnownWeightBytes : null;
    public bool HasCompleteTensorRanges => Issues.Count == 0;
    public uint Alignment { get; }
    public ulong AccountedMetadataBytes { get; }
}
