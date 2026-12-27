using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

// Other configurations/vocabularies require their own validated profile.
internal sealed class MarianProfile(GgufTensorInfo[] tensors, MarianAdapter adapter, bool packDecoder, bool batchVocabulary,
    bool filterVocabulary = false)
    : ValidatedModelProfile(tensors,
    32 * 1024 * 1024UL + (packDecoder ? MarianPackedWeights.Reservation(tensors) : 0) +
        (batchVocabulary ? MarianVocabularyBatch.Reservation : 0) +
        (filterVocabulary ? VocabularyFilter.StorageBytes(MarianVocabularyBatch.HiddenSize, MarianVocabularyBatch.Columns) : 0),
        MarianBuffers.Bytes + 16 * 1024 * 1024UL)
{
    internal WeightEncoding Storage(int slot) => (WeightEncoding)Tensors[slot].Type;
    internal int RowBytes(int slot) => checked((int)(Tensors[slot].ByteLength!.Value / (Tensors[slot].Dimensions.Count == 2 ? Tensors[slot].Dimensions[1] : 1UL)));
    internal bool PackDecoder { get; } = packDecoder;
    internal MarianAdapter Adapter { get; } = adapter;
    internal bool BatchVocabulary { get; } = batchVocabulary;
    internal bool FilterVocabulary { get; } = filterVocabulary;
    internal static MarianProfile? Validate(ModelValidationContext context, CancellationToken ct, MarianAdapter adapter,
        bool usePackedAdapter, bool useBatchedAdapter)
    {
        var doc = context.Document; var issues = context.Diagnostics;
        int before = issues.Count;
        string? Text(string key) => doc.Metadata.TryGetValue(key, out var v) && v.Type == GgufValueType.String ? (string)v.Value : null;
        bool Number(string key, uint expected) => doc.Metadata.TryGetValue(key, out var v) && v.Type == GgufValueType.UInt32 && (uint)v.Value == expected;
        void Invalid(string key) => issues.Add(EngineError.InvalidModelSchema, key, null, "Expected the frozen OPUS en-zh Marian v1 schema.");
        if (Text("maomi.profile") != "maomi-marian" || !Number("maomi.schema_version", 1) || !Number("maomi.marian.profile_version", 1))
        { issues.Add(EngineError.UnsupportedProfile, "maomi.profile", null, "Only maomi-marian schema/profile version 1 is implemented."); return null; }
        string? precision = Text("maomi.marian.precision");
        if (precision is not ("F32" or "F16" or "Q8_0"))
        { issues.Add(EngineError.UnsupportedProfile, "maomi.marian.precision", null, "Marian supports F32, packed F16 and Q8_0."); return null; }
        if (!Number("general.quantization_version", 2)) Invalid("general.quantization_version");
        if (!BitConverter.IsLittleEndian) Invalid("endianness");
        string? config = Text("maomi.marian.config_json");
        if (config is null || config.Length > 16384 || Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(config))) != "bcae8ed74fed77fb51c58462b62397fee6b1a1a34aece79183a0dd02ad329e71") Invalid("maomi.marian.config_json");
        if (Text("maomi.marian.tokenizer.normalizer") != "sentencepiece-nmt_nfkc-darts-v1") Invalid("maomi.marian.tokenizer.normalizer");
        if (Text("maomi.model_revision") != "408d9bc410a388e1d9aef112a2daba955b945255") Invalid("maomi.model_revision");
        if (Text("maomi.marian.aliases_json") != "[[\"model.shared.weight\", \"model.encoder.embed_tokens.weight\", \"model.decoder.embed_tokens.weight\", \"lm_head.weight\"]]") Invalid("maomi.marian.aliases_json");
        var specs = Specs(precision == "F32" ? 0U : precision == "F16" ? 1U : 8U);
        if (doc.Tensors.Count != specs.Count || !doc.HasCompleteTensorRanges) Invalid("tensors");
        GgufTensorInfo[] bindings = new GgufTensorInfo[specs.Count];
        for (int i = 0; i < specs.Count; i++)
        {
            ct.ThrowIfCancellationRequested(); var spec = specs[i];
            var tensor = doc.Tensors.FirstOrDefault(t => t.Name == spec.Name);
            ulong elements = spec.Dimensions.Aggregate(1UL, (a, n) => checked(a * n));
            ulong bytes = spec.Type switch { 24 => elements, 26 or 0 => elements * 4, 1 => elements * 2, 8 => elements / 32 * 34, _ => 0 };
            if (tensor is null || tensor.Type != spec.Type || !tensor.Dimensions.SequenceEqual(spec.Dimensions) || tensor.ByteLength != bytes) { Invalid(spec.Name); continue; }
            bindings[i] = tensor;
            if (i < TokenizerSpecs.Length)
            {
                byte[] data = new byte[checked((int)bytes)]; context.ReadTensorBytes(tensor, 0, data, ct);
                if (Convert.ToHexStringLower(SHA256.HashData(data)) != TokenizerSpecs[i].Sha256) Invalid(spec.Name);
            }
        }
        if (issues.Count != before) return null;
        bool compact = usePackedAdapter && precision == "F16" &&
            context.Kernels.Mode == Execution.CpuKernelMode.Avx2 && context.Kernels.UsesFma;
        bool batched = useBatchedAdapter && precision == "F32" && context.Kernels.Mode == Execution.CpuKernelMode.Avx2;
        return new(bindings, adapter, compact, batched, batched && adapter.FilterVocabulary && context.Kernels.UsesFma);
    }
    private sealed record Spec(string Name, uint Type, ulong[] Dimensions);
    private static List<Spec> Specs(uint matrixType)
    {
        List<Spec> s = TokenizerSpecs.Select(t => new Spec(t.Name, t.Type, [t.Elements])).ToList();
        s.Add(new("final_logits_bias", 0, [65001, 1])); s.Add(new("model.shared.weight", matrixType, [512, 65001]));
        void Vector(string name, int n) => s.Add(new(name, 0, [(ulong)n]));
        void Linear(string prefix, int input = 512, int output = 512) { s.Add(new(prefix + ".weight", matrixType, [(ulong)input, (ulong)output])); Vector(prefix + ".bias", output); }
        void Norm(string prefix) { Vector(prefix + ".weight", 512); Vector(prefix + ".bias", 512); }
        foreach (string side in new[] { "encoder", "decoder" })
        {
            s.Add(new($"model.{side}.embed_positions.weight", 0, [512, 512]));
            for (int l = 0; l < 6; l++)
            {
                string p = $"model.{side}.layers.{l}.";
                foreach (string a in new[] { "q_proj", "k_proj", "v_proj", "out_proj" }) Linear(p + "self_attn." + a);
                Norm(p + "self_attn_layer_norm");
                if (side == "decoder") { foreach (string a in new[] { "q_proj", "k_proj", "v_proj", "out_proj" }) Linear(p + "encoder_attn." + a); Norm(p + "encoder_attn_layer_norm"); }
                Linear(p + "fc1", 512, 2048); Linear(p + "fc2", 2048, 512); Norm(p + "final_layer_norm");
            }
        }
        return s;
    }
    private static readonly (string Name, uint Type, ulong Elements, string Sha256)[] TokenizerSpecs =
    [
        ("tokenizer.model.tokens.utf8", 24, 561765, "3cf85255658e9f6ed0a6371f0e486624e2c4d5c87a397873dcc77c42ccec8fc0"),
        ("tokenizer.model.tokens.offsets", 26, 65002, "3607734918671b626c4a55b3f86ae8ec563cc349f558c38c75588c9847b118a6"),
        ("tokenizer.source.tokens.utf8", 24, 280627, "2cce37358b77b183516c78c4a56bc660e7ebba79834042837cfe5536c1c5ff9e"),
        ("tokenizer.source.tokens.offsets", 26, 32001, "8bf76286f9c01133f533b39b010bd3160bad5103538f2e4a8af61ba2ae0be89e"),
        ("tokenizer.source.scores", 0, 32000, "62559dd3abf889267a4de1903b5b7907a92d807a29c5866951f558cc91708c3a"),
        ("tokenizer.source.types", 24, 32000, "0d9468ea24ee88c7990738b2bd3c5362d0a2cb13b88cbbd107a2cf8503884e9d"),
        ("tokenizer.source.model_ids", 26, 32000, "8e82f9449fc7d91959a1db6848293ef8f9069dca312afc117817f3e44e65dd1d"),
        ("tokenizer.target.tokens.utf8", 24, 278792, "f24e2bb45809bd22fd4f2cf0283f4d858498a1ef8a0d8746fcc390d7cc1d1763"),
        ("tokenizer.target.tokens.offsets", 26, 32001, "9cdd5ed312762ccdbe12126541c1fc799def382c8f2cf7629fb7ecc18f3cb0e9"),
        ("tokenizer.target.scores", 0, 32000, "a4862e5548b1da239e3ac2b4aea6458b7b4a8e5f85a2702cf3ecde456c7b308d"),
        ("tokenizer.target.types", 24, 32000, "0d9468ea24ee88c7990738b2bd3c5362d0a2cb13b88cbbd107a2cf8503884e9d"),
        ("tokenizer.target.model_ids", 26, 32000, "cbc9adcfd76d53eaac1e8daa01e957dc4e6d2bc17ebda607ed4858e397a9e2e8"),
        ("tokenizer.normalizer.charsmap", 24, 237538, "cab969cc39d743f8402e6fd752a0916e71839bcb27171ca72191336b7f71b4bc"),
    ];
}
