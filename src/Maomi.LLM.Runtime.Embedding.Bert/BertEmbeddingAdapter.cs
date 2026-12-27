using System.Buffers.Binary;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Embedding.Bert;

/// <summary>Closed native BERT family adapter. Hosts register a family explicitly; arbitrary BERT configs are rejected.</summary>
public sealed class BertEmbeddingAdapter : ModelAdapter<BertEmbeddingProfile, BertEmbeddingConstants>
{
    private readonly BertEmbeddingDefinition[] _definitions;
    internal bool Packed { get; init; }
    public BertEmbeddingAdapter(string architecture, params BertEmbeddingDefinition[] definitions) : base(architecture, 32 * 1024 * 1024, 512)
    {
        ArgumentNullException.ThrowIfNull(definitions);
        if (definitions.Length is < 1 or > 32) throw new ArgumentException("Expected 1..32 frozen definitions.", nameof(definitions));
        _definitions = definitions.ToArray();
        foreach (var definition in _definitions) definition.Validate();
        if (_definitions.Select(x => x.ConfigSha256).Distinct(StringComparer.Ordinal).Count() != _definitions.Length)
            throw new ArgumentException("Ambiguous config identities.", nameof(definitions));
    }
    public override string? SafetensorsModelType => "bert";
    protected override BertEmbeddingProfile? Validate(ModelValidationContext context, CancellationToken ct)
    {
        if (context.Document.FileFormat != ModelFileFormat.Safetensors || !BitConverter.IsLittleEndian)
        { context.Diagnostics.Add(EngineError.UnsupportedProfile, "format", null, "This family executes little-endian native safetensors."); return null; }
        string config = Hash(context.ReadCompanionFile("config.json", 65536, ct));
        var definition = _definitions.SingleOrDefault(x => x.ConfigSha256 == config);
        if (definition is null)
        { context.Diagnostics.Add(EngineError.UnsupportedProfile, "config.json", null, "No frozen family profile matches this source configuration."); return null; }
        if (Hash(context.ReadCompanionFile("tokenizer.json", 2 * 1024 * 1024, ct)) != definition.TokenizerSha256)
        { context.Diagnostics.Add(EngineError.UnsupportedProfile, "tokenizer.json", null, "Tokenizer rules differ from the frozen source."); return null; }
        var vocabulary = context.ReadCompanionFile("vocab.txt", 1024 * 1024, ct);
        if (Hash(vocabulary) != definition.VocabularySha256)
        { context.Diagnostics.Add(EngineError.InvalidModelSchema, "vocab.txt", null, "Vocabulary identity mismatch."); return null; }
        var words = BertWordPieceTokenizer.DecodeVocabulary(vocabulary.Span, definition.VocabularySize);
        if (words == null)
        { context.Diagnostics.Add(EngineError.InvalidModelSchema, "vocab.txt", null, "Vocabulary size or special IDs differ."); return null; }
        var specs = Specs(definition); var lookup = context.Document.Tensors.ToDictionary(x => x.Name, StringComparer.Ordinal);
        var bindings = new GgufTensorInfo[specs.Count]; int before = context.Diagnostics.Count;
        for (int i = 0; i < specs.Count; i++)
        {
            var (name, shape) = specs[i];
            ct.ThrowIfCancellationRequested();
            if (!lookup.Remove(name, out var tensor) || !BertTensorShape.Matches(tensor.Dimensions, shape))
                context.Diagnostics.Add(EngineError.InvalidModelSchema, name, null, "BERT weight name/shape mismatch.");
            else if (tensor.SourceDtype != definition.WeightDtype || tensor.Type != (definition.WeightDtype == "F32" ? 0U : 1U))
                context.Diagnostics.Add(EngineError.UnsupportedTensorType, name, null, "Weight dtype differs from the pinned source.");
            else bindings[i] = tensor;
        }
        // Upstream checkpoints may include unused BERT pooler weights and legacy integer buffers.
        // Validate these explicitly instead of silently ignoring unknown tensors.
        bool poolWeight = lookup.ContainsKey("pooler.dense.weight"), poolBias = lookup.ContainsKey("pooler.dense.bias");
        if (poolWeight != poolBias) context.Diagnostics.Add(EngineError.InvalidModelSchema, "pooler", null, "Incomplete optional pooler.");
        Span<byte> integerBytes = stackalloc byte[4096];
        foreach (var tensor in context.Document.Tensors)
        {
            if (!lookup.ContainsKey(tensor.Name)) continue;
            if (tensor.Name is "pooler.dense.weight" or "pooler.dense.bias")
            {
                ulong[] dims = tensor.Name.EndsWith("weight", StringComparison.Ordinal)
                    ? [(ulong)definition.HiddenSize, (ulong)definition.HiddenSize] : [(ulong)definition.HiddenSize];
                if (tensor.SourceDtype != definition.WeightDtype || !tensor.Dimensions.SequenceEqual(dims))
                    context.Diagnostics.Add(EngineError.InvalidModelSchema, tensor.Name, null, "Optional pooler dtype/shape mismatch.");
            }
            else if (tensor.Name is "embeddings.position_ids" or "embeddings.token_type_ids")
            {
                if (tensor.SourceDtype != "I64" || !tensor.Dimensions.SequenceEqual(new ulong[] { 512, 1 }))
                    context.Diagnostics.Add(EngineError.InvalidModelSchema, tensor.Name, null, "Invalid optional integer buffer.");
                else
                {
                    context.ReadTensorBytes(tensor, 0, integerBytes, ct);
                    for (int i = 0; i < 512; i++)
                        if (BinaryPrimitives.ReadInt64LittleEndian(integerBytes[(i * 8)..]) != (tensor.Name.EndsWith("position_ids", StringComparison.Ordinal) ? i : 0))
                        { context.Diagnostics.Add(EngineError.InvalidModelSchema, tensor.Name, null, "Integer buffer contents differ."); break; }
                }
            }
            else context.Diagnostics.Add(EngineError.InvalidModelSchema, tensor.Name, null, "Unknown BERT tensor.");
        }
        ct.ThrowIfCancellationRequested();
        return context.Diagnostics.Count == before ? new(definition, bindings, Array.AsReadOnly(words), Packed) : null;
    }
    private static string Hash(ReadOnlyMemory<byte> bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes.Span));
    protected override BertEmbeddingConstants BuildConstants(BertEmbeddingProfile profile, ModelLoadContext context, CancellationToken ct)
        => new(profile, ct);
    internal static List<(string Name, int[] Shape)> Specs(BertEmbeddingDefinition d)
    {
        int h = d.HiddenSize, i = d.IntermediateSize;
        List<(string, int[])> specs = [("embeddings.LayerNorm.bias", [h]), ("embeddings.LayerNorm.weight", [h]),
            ("embeddings.position_embeddings.weight", [512, h]), ("embeddings.token_type_embeddings.weight", [2, h]),
            ("embeddings.word_embeddings.weight", [d.VocabularySize, h])];
        for (int l = 0; l < d.Layers; l++)
        {
            string p = $"encoder.layer.{l}.";
            foreach (var item in new (string, int[])[] {
                ("attention.output.LayerNorm.bias",[h]),("attention.output.LayerNorm.weight",[h]),
                ("attention.output.dense.bias",[h]),("attention.output.dense.weight",[h,h]),
                ("attention.self.key.bias",[h]),("attention.self.key.weight",[h,h]),
                ("attention.self.query.bias",[h]),("attention.self.query.weight",[h,h]),
                ("attention.self.value.bias",[h]),("attention.self.value.weight",[h,h]),
                ("intermediate.dense.bias",[i]),("intermediate.dense.weight",[i,h]),
                ("output.LayerNorm.bias",[h]),("output.LayerNorm.weight",[h]),
                ("output.dense.bias",[h]),("output.dense.weight",[h,i]) }) specs.Add((p + item.Item1, item.Item2));
        }
        return specs;
    }
}

public sealed class BertEmbeddingProfile : ValidatedModelProfile
{
    internal BertEmbeddingProfile(BertEmbeddingDefinition definition, GgufTensorInfo[] tensors, IReadOnlyList<string> words, bool packed)
        : this(definition, tensors, words, packed, BertWorkspace.Plan(BertEmbeddingDefinition.MaxTokens, definition.HiddenSize, definition.IntermediateSize)) { }
    private BertEmbeddingProfile(BertEmbeddingDefinition definition, GgufTensorInfo[] tensors, IReadOnlyList<string> words, bool packed, ExecutionPlan plan)
        : base(tensors, 16 * 1024 * 1024 + (packed ? BertPackedWeights.Reservation(definition.Layers, definition.HiddenSize) : 0UL), checked((ulong)plan.PeakWorkspaceBytes + 16 * 1024 * 1024))
    {
        Definition = definition; Vocabulary = words; Plan = plan; Packed = packed;
        if (definition.LowerCase) ContinuationPairs = BertWorkspace.ContinuationPairs(words);
    }
    internal uint[]? ContinuationPairs { get; }
    internal bool Packed { get; }
    internal ExecutionPlan Plan { get; }
    public BertEmbeddingDefinition Definition { get; }
    internal IReadOnlyList<string> Vocabulary { get; }
    public override string? ProfileName => "maomi." + Definition.Id + ".native." + Definition.WeightDtype.ToLowerInvariant() + ".v1";
    internal WeightEncoding SlotEncoding(int slot) => (WeightEncoding)Tensors[slot].Type;
    internal int RowBytes(int slot) => checked((int)(Tensors[slot].ByteLength!.Value / (Tensors[slot].Dimensions.Count == 2 ? Tensors[slot].Dimensions[1] : 1UL)));
}

public sealed class BertEmbeddingConstants : LoadedModelConstants
{
    internal BertEmbeddingConstants(BertEmbeddingProfile profile, CancellationToken ct)
    {
        if (profile.Packed) Packed = new(profile.Definition.Layers);
        Tokenizer = new(profile.Vocabulary, profile.Definition.LowerCase, profile.Definition.StripAccents, ct);
        try { Plan = profile.Plan; ct.ThrowIfCancellationRequested(); }
        catch { Tokenizer.Dispose(); throw; }
    }
    internal BertWordPieceTokenizer Tokenizer { get; }
    internal ExecutionPlan Plan { get; }
    internal BertPackedWeights? Packed { get; }
    public override void Dispose() { Tokenizer.Dispose(); Packed?.Clear(); }
}
