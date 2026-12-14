using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime;

/// <summary>Static inspection results. Estimates are accounting policy, not reservations or RSS limits.</summary>
public sealed class ModelDescriptor
{
    internal ModelDescriptor(GgufDocument? document, ulong? fileBytes, CapabilityReport capability,
        ValidatedModelProfile? validatedProfile, ModelAdapter? adapter = null)
    {
        Document = document;
        FileBytes = fileBytes;
        Capability = capability;
        ValidatedProfile = validatedProfile; Adapter = adapter;
        if (document is null) return;
        FileFormat = document.FileFormat;
        FileVersion = document.FileFormat == ModelFileFormat.Gguf ? 3U : null;
        Architecture = Text(document, "general.architecture");
        Profile = Text(document, "maomi.profile") ?? validatedProfile?.ProfileName;
        Name = Text(document, "general.name");
        SchemaVersion = document.Metadata.TryGetValue("maomi.schema_version", out GgufValue? value) &&
            value.Type == GgufValueType.UInt32 ? (uint)value.Value : null;
        // Reader accounting already covers directory + metadata; retain its conservative allowance.
        // 2048 covers descriptor/report/profile headers and fixed inspection bookkeeping.
        // Per tensor: retained capability objects, list references and bounded diagnostic allowance.
        EstimatedMetadataBytes = checked(document.AccountedMetadataBytes + 2048 +
            (ulong)document.Tensors.Count * 512 + (ulong)capability.Issues.Count * 512);
        EstimatedConstantBytes = validatedProfile?.ConstantBytes ?? 0UL;
        // Immutable adapter-declared workspace ledger.
        EstimatedSessionWorkspaceBytes = validatedProfile?.SessionWorkspaceBytes;
    }

    private static string? Text(GgufDocument document, string key) =>
        document.Metadata.TryGetValue(key, out GgufValue? value) && value.Type == GgufValueType.String ? (string)value.Value : null;

    public uint? FileVersion { get; }
    public ModelFileFormat? FileFormat { get; }
    public ulong? FileBytes { get; }
    public string? Name { get; }
    public string? Architecture { get; }
    public string? Profile { get; }
    public uint? SchemaVersion { get; }
    public GgufDocument? Document { get; }
    public IReadOnlyList<GgufTensorInfo> Tensors => Document?.Tensors ?? Array.Empty<GgufTensorInfo>();
    public ulong? WeightBytes => Document?.WeightBytes;
    public ulong? KnownWeightBytes => Document?.KnownWeightBytes;
    public ulong? EstimatedMetadataBytes { get; }
    public ulong? EstimatedConstantBytes { get; }
    public ulong? EstimatedSessionWorkspaceBytes { get; }
    public ulong? EstimatedModelBytes => WeightBytes is { } weights && EstimatedMetadataBytes is { } metadata &&
        EstimatedConstantBytes is { } constants ? checked(weights + metadata + constants) : null;
    public CapabilityReport Capability { get; }
    public ValidatedModelProfile? ValidatedProfile { get; }
    internal ModelAdapter? Adapter { get; }
}
