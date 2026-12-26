using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

internal sealed class JevEmbedProfile(JevEmbedSpec spec, GgufTensorInfo[] bindings, JevEmbedBuffers buffers, bool int8, JevEmbedAdapter adapter) : ValidatedModelProfile(bindings,
    256UL * 1024 * 1024 + (int8 ? JevInt8Projection.ResidentBytes(spec) : 0),
    (ulong)buffers.CapacityBytes + 63 + 256 + 16UL * 1024 * 1024)
{
    // Only path-bound adapters are created per registration. Ordinary session
    // factories must still reject another instance with an equivalent schema.
    internal JevEmbedAdapter Adapter { get; } = adapter.PackedPath is not null ? adapter :
        spec.IsQwen3 ? (int8 ? JevEmbedRuntime.Qwen3Int8 : JevEmbedRuntime.Qwen3) :
                       (int8 ? JevEmbedRuntime.Qwen2Int8 : JevEmbedRuntime.Qwen2);
    internal bool Int8 { get; } = int8;
    internal bool IsOriginal => Tensors.Count == Spec.LearnedCount;
    internal JevEmbedBuffers Buffers { get; } = buffers;
    internal JevEmbedSpec Spec { get; } = spec;
    public override string ProfileName => Int8 ? Spec.Profile + ".ffn-int8-128.v1" : Spec.Profile;
    internal static JevEmbedProfile? Validate(ModelValidationContext context, JevEmbedSpec spec, CancellationToken ct, bool int8, JevEmbedAdapter adapter)
    {
        var doc = context.Document; var issues = context.Diagnostics; int before = issues.Count;
        if (int8 && !JevInt8Projection.Supported(context.Kernels))
        {
            issues.Add(EngineError.UnsupportedInstructionSet, "cpu", null,
                "JevEmbed INT8 requires .NET 10+, AVX2, FMA, AVX-VNNI and AllowFp32Accumulation.");
            return null;
        }
        void Invalid(string key) => issues.Add(EngineError.InvalidModelSchema, key, null, "JevEmbed metadata/tensor differs from the frozen F32 profile.");
        if (doc.FileFormat == ModelFileFormat.Safetensors)
        {
            if (!BitConverter.IsLittleEndian || !doc.HasCompleteTensorRanges || doc.Tensors.Count != spec.LearnedCount)
            { Invalid("tensors"); return null; }
            var rawConfig = context.ReadCompanionFile("config.json", 4096, ct);
            if (Convert.ToHexStringLower(SHA256.HashData(rawConfig.Span)) != spec.ConfigHash)
            { Invalid("config.json"); return null; }
            var shapes = spec.TensorSpecs();
            var original = new GgufTensorInfo[spec.LearnedCount];
            var source = doc.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
            for (int i = 0; i < original.Length; i++)
            {
                var (name, shape) = shapes[i];
                if (!source.TryGetValue(name, out var t) || t.SourceDtype != "F32" ||
                    !t.Dimensions.SequenceEqual(shape.AsEnumerable().Reverse().Select(x => (ulong)x)))
                { Invalid(name); return null; }
                original[i] = t;
            }
            context.VerifyCompanion(spec.TokenizerFile, ct);
            context.VerifyFileSha256(spec.SourceHash, ct);
            return new(spec, original, new(spec, int8), int8, adapter);
        }
        if (Text(doc, "maomi.profile") != spec.Profile)
        { issues.Add(EngineError.UnsupportedProfile, "maomi.profile", null, "Only the exact JevEmbed derived GGUF F32 profile is supported."); return null; }
        if (doc.FileFormat != ModelFileFormat.Gguf || !BitConverter.IsLittleEndian) { Invalid("format/endianness"); return null; }
        foreach (var (key, value) in new (string, string)[] {
            ("general.architecture",spec.Architecture),("general.name",spec.Profile),("general.license","apache-2.0"),
            ("maomi.pooling",spec.Causal ? "last" : "mean"),("maomi.source_sha256",spec.SourceHash),
            ("maomi.config_sha256",spec.ConfigHash),("maomi.tokenizer_sha256",spec.TokenizerHash),
            ("maomi.rope.cos_sha256",spec.CosHash),("maomi.rope.sin_sha256",spec.SinHash) })
            if (Text(doc, key) != value) Invalid(key);
        foreach (var (key, value) in new (string, uint)[] { ("general.alignment",32),("maomi.schema_version",1),("maomi.max_tokens",1024) })
            if (!doc.Metadata.TryGetValue(key, out var v) || v.Type != GgufValueType.UInt32 || (uint)v.Value != value) Invalid(key);
        if (!doc.Metadata.TryGetValue("maomi.causal", out var causal) || causal.Type != GgufValueType.Bool || (bool)causal.Value != spec.Causal) Invalid("maomi.causal");
        string? config = Text(doc, "maomi.config");
        if (config is null || config.Length > 4096 || Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(config))) != spec.CompactConfigHash) Invalid("maomi.config");
        var specs = spec.TensorSpecs(); GgufTensorInfo[] bindings = new GgufTensorInfo[specs.Count];
        if (doc.Tensors.Count != specs.Count || !doc.HasCompleteTensorRanges) Invalid("tensors");
        // Reader already rejects duplicate names. Never allocate tokenizer dictionaries before resident admission.
        var byName = doc.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
        for (int i = 0; i < specs.Count; i++)
        {
            ct.ThrowIfCancellationRequested(); var s = specs[i]; var tensor = byName.GetValueOrDefault(s.Name);
            uint type = i == spec.TokenizerSlot ? 24U : 0;
            ulong elements = 1; foreach (int axis in s.Shape) elements = checked(elements * (ulong)axis);
            if (tensor is null || tensor.Type != type || !tensor.Dimensions.SequenceEqual(s.Shape.AsEnumerable().Reverse().Select(x => (ulong)x)) || tensor.ByteLength != elements * (type == 24 ? 1UL : 4UL)) Invalid(s.Name);
            else bindings[i] = tensor;
        }
        if (issues.Count != before) return null;
        Span<byte> scratch = stackalloc byte[64 * 1024];
        foreach (var (slot, expected) in new (int, string)[] { (spec.TokenizerSlot,spec.TokenizerHash),(spec.CosSlot,spec.CosHash),(spec.SinSlot,spec.SinHash) })
        {
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            var tensor = bindings[slot]; long length = checked((long)tensor.ByteLength!.Value);
            for (long offset = 0; offset < length;)
            {
                ct.ThrowIfCancellationRequested(); int count = (int)Math.Min(scratch.Length, length - offset);
                context.ReadTensorBytes(tensor, offset, scratch[..count], ct); hash.AppendData(scratch[..count]); offset += count;
            }
            if (Convert.ToHexStringLower(hash.GetHashAndReset()) != expected) Invalid(tensor.Name + ".sha256");
        }
        // A mapped FFN substitutes learned tensors. Match the whole frozen GGUF
        // export as well as the normal metadata and small-constant checks.
        if (issues.Count == before && adapter.PackedPath is not null)
            context.VerifyFileSha256(spec.IsQwen3
                ? "1948bb187efb3b4dd0b973966e90ff28220b311b7e9c1e1fcc11c2589f850308"
                : "1b6e35a33b87f39e3748312456bf3674f01b0c19a6afa5221074d985fab729b9", ct);
        return issues.Count == before ? new(spec, bindings, new(spec, int8), int8, adapter) : null;
    }
    private static string? Text(GgufDocument doc, string key) => doc.Metadata.TryGetValue(key, out var v) && v.Type == GgufValueType.String ? (string)v.Value : null;
}
