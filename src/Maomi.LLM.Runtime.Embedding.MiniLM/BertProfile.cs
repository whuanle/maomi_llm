using Maomi.LLM.Runtime.Extensibility;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Embedding.MiniLM;

internal sealed class BertProfile : ValidatedModelProfile
{
    internal const string Profile = "maomi.minilm-l6-v2.f32.v1";
    internal const string F16Profile = "maomi.minilm-l6-v2.f16.v1", Q8Profile = "maomi.minilm-l6-v2.q8_0.v1";
    internal const string StoragePolicy = "rank2-learned-matrices-including-embeddings-and-pooler;rank1-bias-and-layernorm-f32";
    internal const int Hidden = 384, MaxTokens = 256, Vocabulary = 30522;
    private readonly IReadOnlyList<GgufTensorInfo> _tensors;
    internal IReadOnlyList<GgufValue> VocabularyItems { get; }
    internal WeightEncoding SlotEncoding(int slot) => (WeightEncoding)_tensors[slot].Type;
    internal int RowBytes(int slot) => checked((int)(_tensors[slot].ByteLength!.Value / (_tensors[slot].Dimensions.Count == 2 ? _tensors[slot].Dimensions[1] : 1UL)));
    internal BertProfile(GgufTensorInfo[] tensors, IReadOnlyList<GgufValue> vocabulary, bool native = false, bool packed = false) : base(tensors,Vocabulary * 4UL + 32768 + (native ? 8 * 1024 * 1024UL : 0) + (packed ? BertPackedWeights.Reservation(6, Hidden) : 0UL),(ulong)BertBuffers.CapacityBytes + 63 + 256 + 16 * 1024 * 1024)
    {
        _tensors = Array.AsReadOnly(tensors); Packed = packed; VocabularyItems = vocabulary;
        ProfileName = native ? "maomi.minilm-l6-v2.safetensors.f32.v1" : null;
        ContinuationPairs = BertWorkspace.ContinuationPairs(vocabulary.Select(static item => (string)item.Value));
    }
    internal uint[] ContinuationPairs { get; }
    internal bool Packed { get; }
    public override string? ProfileName { get; }
    internal BertConstants BuildConstants(CancellationToken ct)
    { ct.ThrowIfCancellationRequested(); BertConstants constants=new(this,ct); try { ct.ThrowIfCancellationRequested(); return constants; } catch { constants.Dispose(); throw; } }
    internal static BertProfile? Validate(GgufDocument doc, ModelDiagnostics issues, CancellationToken ct, bool packed = false)
    {
        int before = issues.Count;
        string? profile = Text(doc, "maomi.profile");
        if (profile is not null && profile is not (Profile or F16Profile or Q8Profile)) { issues.Add(EngineError.UnsupportedProfile, "maomi.profile", null, "BERT profile is not implemented."); return null; }
        if (doc.Metadata.TryGetValue("maomi.schema_version", out var version) && version.Type == GgufValueType.UInt32 && (uint)version.Value != 1)
        { issues.Add(EngineError.UnsupportedProfile, "maomi.schema_version", null, "BERT schema version is not implemented."); return null; }
        void Invalid(string key) => issues.Add(EngineError.InvalidModelSchema, key, null, "Metadata or tensor does not match the frozen MiniLM precision v1 schema.");
        if (profile is null) Invalid("maomi.profile");
        uint matrixType = profile == F16Profile ? 1U : profile == Q8Profile ? 8U : 0U;
        if (matrixType != 0 && (version is null || Text(doc, "maomi.storage_policy") != StoragePolicy)) Invalid("maomi.schema_version/storage_policy");
        if (matrixType == 8 && (!doc.Metadata.TryGetValue("general.quantization_version", out var qv) || qv.Type != GgufValueType.UInt32)) Invalid("general.quantization_version");
        else if (matrixType == 8 && (uint)doc.Metadata["general.quantization_version"].Value != 2)
        { issues.Add(EngineError.UnsupportedQuantizationVersion, "general.quantization_version", null, "Q8_0 requires quantization version 2."); return null; }
        if (version is not null && version.Type != GgufValueType.UInt32) Invalid("maomi.schema_version");
        if (!BitConverter.IsLittleEndian) { issues.Add(EngineError.UnsupportedProfile, "endianness", null, "Native F32 requires little endian."); return null; }
        foreach (var pair in new[] { ("maomi.source_sha256", "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"), ("maomi.pooling", "attention-mask-mean-including-special-tokens-l2-normalized"), ("tokenizer.ggml.model", "bert") })
            if (Text(doc, pair.Item1) != pair.Item2) Invalid(pair.Item1);
        foreach (var pair in new[] { ("maomi.max_tokens", 256U), ("tokenizer.ggml.bos_token_id", 101U), ("tokenizer.ggml.eos_token_id", 102U), ("tokenizer.ggml.padding_token_id", 0U), ("tokenizer.ggml.unknown_token_id", 100U) })
            if (!doc.Metadata.TryGetValue(pair.Item1, out var value) || value.Type != GgufValueType.UInt32 || (uint)value.Value != pair.Item2) Invalid(pair.Item1);
        // These digests bind every field of the frozen compact JSON contracts, including
        // epsilon, exact activation, tokenizer added-token flags and post-processing rules.
        foreach (var pair in new[] { ("maomi.bert_config", "0e353a830e95e6f012675b8e158eceb06540cf5cbe836149f49450622428eb14"), ("maomi.tokenizer_rules", "f84dbbd7b5c72316bf667aab30c3a76438ba44ca3d0ad836c2fd706acc79eca9") })
        {
            string? json = Text(doc, pair.Item1);
            if (json is null || json.Length > 32768 || Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(json))) != pair.Item2) Invalid(pair.Item1);
        }
        IReadOnlyList<GgufValue>? vocab = null;
        if (doc.Metadata.TryGetValue("tokenizer.ggml.tokens", out var tokens) && tokens.Type == GgufValueType.Array && tokens.ElementType == GgufValueType.String && tokens.Items.Count == Vocabulary)
        {
            vocab = tokens.Items;
            // No persistent lookup or duplicate token strings are allocated during Inspect.
            // A delimiter-bound digest pins the full frozen vocabulary and all token IDs.
            foreach (var p in new[] { (0, "[PAD]"), (100, "[UNK]"), (101, "[CLS]"), (102, "[SEP]"), (103, "[MASK]") })
                if ((string)vocab[p.Item1].Value != p.Item2) Invalid("tokenizer.ggml.tokens");
            using var vocabularyHash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            Span<byte> tokenBytes = stackalloc byte[8192];
            int used = 0;
            foreach (var token in vocab)
            {
                ct.ThrowIfCancellationRequested(); string text = (string)token.Value;
                if (text.Length is < 1 or > 256) { Invalid("tokenizer.ggml.tokens"); break; }
                // Preserve the delimiter-bound byte stream while batching hash updates.
                if (tokenBytes.Length - used < text.Length * 3 + 1)
                {
                    vocabularyHash.AppendData(tokenBytes[..used]);
                    used = 0;
                }
                used += Encoding.UTF8.GetBytes(text.AsSpan(), tokenBytes[used..]);
                tokenBytes[used++] = 0;
            }
            vocabularyHash.AppendData(tokenBytes[..used]);
            if (Convert.ToHexStringLower(vocabularyHash.GetHashAndReset()) != "7fcb8cd30dada37c5ea1b8c4515a164faace91a25818e35e6bc40588257505ac") Invalid("tokenizer.ggml.tokens");
        }
        else Invalid("tokenizer.ggml.tokens");
        var specs = Specs();
        GgufTensorInfo[] bindings = new GgufTensorInfo[specs.Count];
        try
        {
            string? mapText = Text(doc, "maomi.tensor_map"), integerText = Text(doc, "maomi.integer_constants");
            if (mapText is null || mapText.Length > 32768 || integerText is null || integerText.Length > 8192) { Invalid("maomi.tensor_map/integer_constants"); return null; }
            using var map = JsonDocument.Parse(mapText, new JsonDocumentOptions { MaxDepth = 16 });
            if (map.RootElement.ValueKind != JsonValueKind.Object || map.RootElement.EnumerateObject().Count() != 104) Invalid("maomi.tensor_map");
            var byName = doc.Tensors.ToDictionary(t => t.Name, StringComparer.Ordinal);
            for (int i = 0; i < specs.Count; i++)
            {
                ct.ThrowIfCancellationRequested(); var spec = specs[i];
                if (!map.RootElement.TryGetProperty(spec.Name, out var row) || row.EnumerateObject().Count() != 3 || row.GetProperty("tensor").GetString() != $"t{i + 1}" || row.GetProperty("source_dtype").GetString() != "float32" || !row.GetProperty("logical_shape").EnumerateArray().Select(x => x.GetInt32()).SequenceEqual(spec.Shape)) { Invalid(spec.Name); continue; }
                var tensor = byName.GetValueOrDefault($"t{i + 1}");
                uint encoding = spec.Shape.Length == 2 ? matrixType : 0U;
                ulong elements = (ulong)spec.Shape.Aggregate(1L, (a, x) => checked(a * x));
                ulong bytes = encoding == 8 ? elements / 32 * 34 : elements * (encoding == 1 ? 2UL : 4UL);
                if (tensor is null || tensor.Type != encoding || !tensor.Dimensions.SequenceEqual(spec.Shape.AsEnumerable().Reverse().Select(x => (ulong)x)) || tensor.ByteLength != bytes) Invalid(spec.Name);
                else bindings[i] = tensor;
            }
            var integerMap = map.RootElement.GetProperty("embeddings.position_ids");
            if (integerMap.EnumerateObject().Count() != 3 || integerMap.GetProperty("integer_metadata").GetString() != "embeddings.position_ids" || integerMap.GetProperty("source_dtype").GetString() != "int64" || !integerMap.GetProperty("logical_shape").EnumerateArray().Select(x => x.GetInt32()).SequenceEqual(new[] { 1, 512 })) Invalid("maomi.tensor_map.position_ids");
            using var integers = JsonDocument.Parse(integerText);
            var ids = integers.RootElement.GetProperty("embeddings.position_ids");
            if (integers.RootElement.EnumerateObject().Count() != 1 || ids.EnumerateObject().Count() != 3 || ids.GetProperty("dtype").GetString() != "int64" || !ids.GetProperty("logical_shape").EnumerateArray().Select(x => x.GetInt32()).SequenceEqual(new[] { 1, 512 })) Invalid("maomi.integer_constants");
            var rows = ids.GetProperty("values");
            if (rows.GetArrayLength() != 1 || !rows[0].EnumerateArray().Select(x => x.GetInt64()).SequenceEqual(Enumerable.Range(0, 512).Select(x => (long)x))) Invalid("embeddings.position_ids");
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or KeyNotFoundException or FormatException or OverflowException) { Invalid("maomi.tensor_map/integer_constants"); }
        if (doc.Tensors.Count != 103 || !doc.HasCompleteTensorRanges) Invalid("tensors");
        return issues.Count == before && vocab is not null ? new(bindings, vocab, packed: packed) : null;
    }
    private static string? Text(GgufDocument doc, string key) => doc.Metadata.TryGetValue(key, out var v) && v.Type == GgufValueType.String ? (string)v.Value : null;
    internal static List<(string Name, int[] Shape)> Specs()
    {
        List<(string, int[])> s = [("embeddings.LayerNorm.bias", [384]), ("embeddings.LayerNorm.weight", [384]), ("embeddings.position_embeddings.weight", [512, 384]), ("embeddings.token_type_embeddings.weight", [2, 384]), ("embeddings.word_embeddings.weight", [30522, 384])];
        for (int l = 0; l < 6; l++)
        {
            string p = $"encoder.layer.{l}.";
            foreach (var x in new (string, int[])[] { ("attention.output.LayerNorm.bias", [384]), ("attention.output.LayerNorm.weight", [384]), ("attention.output.dense.bias", [384]), ("attention.output.dense.weight", [384, 384]), ("attention.self.key.bias", [384]), ("attention.self.key.weight", [384,384]), ("attention.self.query.bias", [384]), ("attention.self.query.weight", [384,384]), ("attention.self.value.bias", [384]), ("attention.self.value.weight", [384,384]), ("intermediate.dense.bias", [1536]), ("intermediate.dense.weight", [1536,384]), ("output.LayerNorm.bias", [384]), ("output.LayerNorm.weight", [384]), ("output.dense.bias", [384]), ("output.dense.weight", [384,1536]) }) s.Add((p + x.Item1, x.Item2));
        }
        s.Add(("pooler.dense.bias", [384])); s.Add(("pooler.dense.weight", [384,384])); return s;
    }
}

internal sealed class BertConstants : LoadedModelConstants
{
    internal BertConstants(BertProfile profile, CancellationToken ct)
    {
        if (profile.Packed) Packed = new(6);
        Tokenizer = new(profile.VocabularyItems, ct);
        try { Plan = BertBuffers.Plan; ct.ThrowIfCancellationRequested(); }
        catch { Tokenizer.Dispose(); throw; }
    }
    internal BertWordPieceTokenizer Tokenizer { get; }
    private ExecutionPlan? _plan;
    internal ExecutionPlan Plan { get => _plan ?? throw new ObjectDisposedException(nameof(BertConstants)); private set => _plan = value; }
    internal BertPackedWeights? Packed { get; }
    public override void Dispose() { Packed?.Clear(); Tokenizer.Dispose(); _plan = null; }
}

internal static class BertBuffers
{
    internal static ExecutionPlan Plan { get; } = BertWorkspace.Plan(BertProfile.MaxTokens, BertProfile.Hidden, 1536);
    internal static int CapacityBytes => Plan.PeakWorkspaceBytes;
}
