using System.Text;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Translation;

// This is a model layout policy, not a GGML tensor type. The frozen source
// schema still defines every tensor name, logical dimension and auxiliary.
internal enum TranslationEncoding { Bf16, Q8_0, Q4_K, Q4_K_M }

internal static class TranslationWeights
{
    // Upstream files have no Maomi auxiliaries. Pin the original revision as a whole:
    // authenticating the header and data on the mapping handle also fixes shapes and offsets.
    internal static GgufTensorInfo[] BindOriginal(ModelValidationContext context, string configHash,
        string modelHash, int count, string prefix, CancellationToken ct, params ModelCompanion[] companions)
    {
        var config = context.ReadCompanionFile("config.json", 64 * 1024, ct);
        if (!Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(config.Span))
            .Equals(configHash, StringComparison.OrdinalIgnoreCase))
            throw new EngineException(EngineError.InvalidModelSchema, "Unexpected upstream model configuration.", "config.json");
        var tensors = context.Document.Tensors.Where(t => t.Name.StartsWith(prefix, StringComparison.Ordinal)).ToArray();
        if (!context.Document.HasCompleteTensorRanges || tensors.Length != count || tensors.Any(t => t.SourceDtype != "BF16"))
            throw new EngineException(EngineError.InvalidModelSchema, "Unexpected upstream BF16 tensor layout.", "tensors");
        foreach (var file in companions) context.VerifyCompanion(file, ct);
        context.VerifyFileSha256(modelHash, ct);
        return tensors;
    }

    internal static TranslationEncoding Read(ModelValidationContext context, string architecture,
        int configLimit, int manifestLimit, CancellationToken ct,
        out ReadOnlyMemory<byte> config, out ReadOnlyMemory<byte> manifest)
    {
        var doc = context.Document;
        if (doc.FileFormat == ModelFileFormat.Safetensors)
        {
            config = context.ReadCompanionFile("config.json", configLimit, ct);
            manifest = context.ReadCompanionFile("export-manifest.json", manifestLimit, ct);
            return TranslationEncoding.Bf16;
        }
        string Metadata(string suffix, int limit)
        {
            string key = architecture + "." + suffix;
            if (!doc.Metadata.TryGetValue(key, out var field) || field.Type != GgufValueType.String ||
                field.Value is not string value || Encoding.UTF8.GetByteCount(value) > limit)
                throw new EngineException(EngineError.InvalidModelSchema, "Missing or invalid translation metadata.", key);
            return value;
        }
        var encoding = Metadata("encoding", 8) switch
        {
            "Q8_0" => TranslationEncoding.Q8_0,
            "Q4_K" => TranslationEncoding.Q4_K,
            "Q4_K_M" => TranslationEncoding.Q4_K_M,
            _ => throw new EngineException(EngineError.InvalidModelSchema, "Unsupported translation layout.", architecture + ".encoding")
        };
        config = Encoding.UTF8.GetBytes(Metadata("config", configLimit));
        manifest = Encoding.UTF8.GetBytes(Metadata("source_manifest", manifestLimit));
        return encoding;
    }

    internal static bool Matches(GgufTensorInfo tensor, TranslationEncoding encoding, string dtype,
        ulong bytes, ulong[] shape)
    {
        if (encoding == TranslationEncoding.Bf16)
            return tensor.SourceDtype == dtype && tensor.ByteLength == bytes && tensor.Dimensions.SequenceEqual(shape);

        // GGUF stores IndexTranslate's little-endian position IDs as raw bytes.
        if (dtype == "I64") shape[0] = checked(shape[0] * 8);
        if (!tensor.Dimensions.SequenceEqual(shape)) return false;
        uint expected = dtype switch
        {
            "BF16" when shape.Length == 2 => MatrixType(encoding, tensor.Name),
            "BF16" or "F32" => 0,
            "I8" or "I64" => 24,
            _ => uint.MaxValue
        };
        return tensor.Type == expected && GgmlTypeTraits.TryGet(expected, out var traits) &&
            shape[0] % traits.BlockElements == 0 &&
            tensor.ByteLength == tensor.ElementCount / traits.BlockElements * traits.BlockBytes;
    }

    private static uint MatrixType(TranslationEncoding encoding, string name)
    {
        if (encoding == TranslationEncoding.Q8_0) return 8;
        if (encoding == TranslationEncoding.Q4_K) return 12;
        return name.EndsWith("embed_tokens.weight", StringComparison.Ordinal) || name == "lm_head.weight" ||
               name.EndsWith(".v_proj.weight", StringComparison.Ordinal) || name.EndsWith(".down_proj.weight", StringComparison.Ordinal) ||
               name.EndsWith(".qkv_proj.weight", StringComparison.Ordinal) || name.EndsWith(".in_proj_qkv.weight", StringComparison.Ordinal)
            ? 14u : 12u;
    }
}
