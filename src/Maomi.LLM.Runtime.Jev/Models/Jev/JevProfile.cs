using System.Buffers.Binary;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Jev;

/// <summary>Validated immutable JEV v1 constants and tensor directory. Construction is restricted to validation.</summary>
public sealed class ValidatedJevProfile
{
    internal ValidatedJevProfile(string referenceRevision, uint modelGeneration, uint shift1, uint shift2,
        uint embeddingShift, uint thresholdDeny, uint maxUncertainty, GgufTensorInfo[] tensors, byte[] lut)
    {
        ReferenceRevision = referenceRevision;
        ModelGeneration = modelGeneration;
        Shift1 = shift1;
        Shift2 = shift2;
        EmbeddingShift = embeddingShift;
        ThresholdDeny = thresholdDeny;
        MaxUncertainty = maxUncertainty;
        Tensors = Array.AsReadOnly(tensors);
        SigmoidLut = Array.AsReadOnly(lut);
    }

    public string ReferenceRevision { get; }
    public uint ModelGeneration { get; }
    public uint Shift1 { get; }
    public uint Shift2 { get; }
    public uint EmbeddingShift { get; }
    public uint ThresholdDeny { get; }
    public uint MaxUncertainty { get; }
    // Schema order: emb, w1, b1, w2, b2, sigmoid_lut. Each directory entry is immutable.
    public IReadOnlyList<GgufTensorInfo> Tensors { get; }
    public IReadOnlyList<byte> SigmoidLut { get; }
}

internal static class JevProfile
{
    internal const string Architecture = "maomijev";
    internal const string Profile = "jev.int8-recurrent.v1";
    private sealed record TensorSpec(string Name, uint Type, ulong[] Dimensions);
    private static readonly TensorSpec[] Schema =
    [
        new("jev.emb", 24, [16, 1024]), new("jev.w1", 24, [64, 64]), new("jev.b1", 26, [64]),
        new("jev.w2", 24, [64, 4]), new("jev.b2", 26, [4]), new("jev.sigmoid_lut", 26, [256]),
    ];

    internal static ValidatedJevProfile? Validate(ModelValidationContext context,
        ModelDiagnostics issues, CancellationToken cancellationToken)
    {
        GgufDocument document = context.Document;
        int initialIssues = issues.Count;
        string? profile = String(document, "maomi.profile", issues);
        uint? version = UInt32(document, "maomi.schema_version", uint.MaxValue, issues);
        bool unknownProfile = profile is not null && profile != Profile;
        bool unknownSchema = version.HasValue && version != 1;
        if (unknownProfile) issues.Add(EngineError.UnsupportedProfile, "maomi.profile", null, "JEV profile is not implemented.");
        if (unknownSchema) issues.Add(EngineError.UnsupportedProfile, "maomi.schema_version", null, "JEV schema version is not implemented.");
        if (unknownProfile || unknownSchema) return null;

        string? reference = String(document, "maomi.reference_revision", issues);
        uint? generation = UInt32(document, "maomi.jev.model_gen", uint.MaxValue, issues);
        uint? shift1 = UInt32(document, "maomi.jev.shift1", 30, issues);
        uint? shift2 = UInt32(document, "maomi.jev.shift2", 30, issues);
        uint? embShift = UInt32(document, "maomi.jev.emb_shift", 30, issues);
        uint? deny = UInt32(document, "maomi.jev.thresh_deny", 255, issues);
        uint? uncertainty = UInt32(document, "maomi.jev.max_uncertainty", 255, issues);
        GgufTensorInfo[] tensors = new GgufTensorInfo[Schema.Length];
        bool validLutDirectory = false;
        for (int i = 0; i < Schema.Length; i++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            TensorSpec spec = Schema[i];
            GgufTensorInfo? tensor = document.Tensors.FirstOrDefault(t => t.Name == spec.Name);
            if (tensor is null) { Invalid(issues, spec.Name, "Required JEV tensor is missing."); continue; }
            tensors[i] = tensor;
            bool valid = tensor.Type == spec.Type && tensor.Dimensions.SequenceEqual(spec.Dimensions);
            if (!valid) Invalid(issues, spec.Name, "JEV tensor type or dimensions do not match v1 schema.", tensor.DirectoryOffset);
            if (i == Schema.Length - 1) validLutDirectory = valid;
        }
        foreach (GgufTensorInfo tensor in document.Tensors)
            if (!Schema.Any(spec => spec.Name == tensor.Name))
                Invalid(issues, tensor.Name, "Extra tensor is not allowed in JEV v1.", tensor.DirectoryOffset);

        // Read only the required small constant, even when other schema issues exist, to retain all diagnostics.
        byte[]? lut = null;
        if (validLutDirectory)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ulong offset = checked(document.DataOffset + tensors[^1].RelativeOffset);
            Span<byte> bytes = stackalloc byte[1024];
            context.ReadTensorBytes(tensors[^1],0,bytes,cancellationToken);
            lut = new byte[256];
            for (int i = 0; i < lut.Length; i++)
            {
                int value = BinaryPrimitives.ReadInt32LittleEndian(bytes.Slice(i * 4, 4));
                if (value is < 0 or > 255)
                    Invalid(issues, "jev.sigmoid_lut", "JEV LUT I32 value must be in 0..255.", offset + (ulong)(i * 4));
                else lut[i] = (byte)value;
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
        return issues.Count == initialIssues && document.HasCompleteTensorRanges && lut is not null ?
            new(reference!, generation!.Value, shift1!.Value, shift2!.Value, embShift!.Value,
                deny!.Value, uncertainty!.Value, tensors, lut) : null;
    }

    private static string? String(GgufDocument document, string key, ModelDiagnostics issues)
    {
        if (document.Metadata.TryGetValue(key, out GgufValue? value) && value.Type == GgufValueType.String &&
            ((string)value.Value).Length != 0) return (string)value.Value;
        Invalid(issues, key, "Required nonempty STRING metadata is missing or invalid.");
        return null;
    }

    private static uint? UInt32(GgufDocument document, string key, uint maximum, ModelDiagnostics issues)
    {
        if (document.Metadata.TryGetValue(key, out GgufValue? value) && value.Type == GgufValueType.UInt32 &&
            (uint)value.Value <= maximum) return (uint)value.Value;
        Invalid(issues, key, $"Required UINT32 metadata must be in 0..{maximum}.");
        return null;
    }

    private static void Invalid(ModelDiagnostics issues, string name, string message, ulong? offset = null) =>
        issues.Add(EngineError.InvalidModelSchema, name, offset, message);
}
