using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

internal sealed class M2M100Profile : ValidatedModelProfile
{
    internal const int HiddenSize = 1024, AttentionHeads = 16, HeadWidth = HiddenSize / AttentionHeads;
    internal const int FeedForwardSize = 4096, EncoderLayers = 12, VocabularySize = 128112;
    internal const int MaximumSourceTokens = 512, MaximumNewTokens = 160, MaximumPositions = 1024;
    internal const int PositionRows = MaximumPositions + 2;
    internal const int BeginningId = 0, PaddingId = 1, EndId = 2, UnknownId = 3, DecoderStartId = EndId;
    internal const int PositionSlot = 0, SentencePieceSlot = 1, VocabularySlot = 2, SpecialsSlot = 3;

    // Covers the owned positions, parsed tokenizer tables and bounded parser temporaries.
    private const ulong ConstantAllowance = 96 * 1024 * 1024;
    private readonly ExportIdentity _identity;
    private readonly Dictionary<string, int> _slots;

    // Eight hidden rows and block winners, plus the queue, row references and array headers.
    internal static readonly ulong VocabularyReservation = VocabularyBatch.StorageBytes(HiddenSize, VocabularySize);
    internal bool PackDecoder { get; }
    internal bool BatchVocabulary { get; }
    internal bool FilterVocabulary { get; }
    internal required M2M100Adapter Adapter { get; init; }
    private M2M100Profile(ExportIdentity identity, GgufTensorInfo[] tensors, bool packDecoder, bool batchVocabulary, bool filterVocabulary)
        : base(tensors, ConstantAllowance + (packDecoder ? M2M100PackedProjection.Reservation(tensors, filterVocabulary) : 0) +
            (batchVocabulary ? VocabularyReservation : 0) +
            (filterVocabulary ? VocabularyFilter.StorageBytes(HiddenSize, VocabularySize) : 0), 0)
    {
        PackDecoder = packDecoder;
        BatchVocabulary = batchVocabulary;
        FilterVocabulary = filterVocabulary;
        _identity = identity;
        _slots = new(tensors.Length, StringComparer.Ordinal);
        for (int index = 0; index < tensors.Length; index++)
            _slots.Add(tensors[index].Name, index);
    }

    internal bool IsOriginal { get; private init; }
    internal static readonly ModelCompanion SentencePieceFile = new("sentencepiece.bpe.model", 2423393,
        "d8f7c76ed2a5e0822be39f0a4f95a55eb19c78f4593ce609e2edbc2aea4d380a");
    internal static readonly ModelCompanion VocabularyFile = new("vocab.json", 3708092,
        "b6e77e474aeea8f441363aca7614317c06381f3eacfe10fb9856d5081d1074cc");

    public override string ProfileName => _identity.Id;
    internal int DecoderLayers => _identity.DecoderLayers;
    internal bool ForceDecoderLanguage => _identity.ForceDecoderLanguage;
    internal bool EncoderUsesTargetLanguage => !ForceDecoderLanguage;
    internal ulong NeuralParameterCount => _identity.NeuralParameterCount;
    internal int Slot(string name) => _slots[name];
    internal string AuxiliaryDigest(int slot) => slot == SpecialsSlot ? _identity.SpecialsDigest : SharedAuxiliary[slot].Digest;

    private sealed record ExportIdentity(
        string Id, int DecoderLayers, bool ForceDecoderLanguage, ulong NeuralParameterCount, string Repository,
        string Revision, string SourceDigest, int SpecialsLength, string SpecialsDigest);

    private static readonly ExportIdentity Large = new(
        "m2m100-418m", 12, true, 483905536, "facebook/m2m100_418M",
        "55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636",
        "d907ea45e4e4b9db163382a6674f6218b3c59566fe06d77f4055c208b4e87ed1", 4342,
        "467a12efbd398a77213919fe451a584e10239a3c93d19014e6e3a1e191615839");

    private static readonly ExportIdentity Small = new(
        "small100", 3, false, 332735488, "alirezamsh/small100",
        "8ab680e26a596d2e3d2d2d17ae0f68df1037328c",
        "dd3b845a36ea4ed90437fd0b9b477e30c21f144d3658679fd5c945e3c96b0fbc", 4345,
        "561f60aaab0be96b11d05d76c23c789fa13a5023c59e7028203aa7856fc92a73");

    private sealed record TensorSpec(string Name, string Dtype, ulong[] Dimensions, string Digest = "");

    private static readonly TensorSpec[] SharedAuxiliary =
    [
        new("maomi.position_embeddings", "F32", [HiddenSize, PositionRows],
            "613daf130d7105e6e63c6f721a4946bd2f7df255e79255ac886b600cdaa34dbe"),
        new("maomi.tokenizer.spm", "I8", [(ulong)SentencePieceFile.Bytes], SentencePieceFile.Sha256),
        new("maomi.tokenizer.vocab_json", "I8", [(ulong)VocabularyFile.Bytes], VocabularyFile.Sha256)
    ];

    internal static M2M100Profile? Validate(ModelValidationContext context, CancellationToken ct,
        M2M100Adapter adapter, bool packDecoder, bool batchVocabulary)
    {
        try
        {
            if (context.Document.FileFormat != ModelFileFormat.Safetensors)
                throw new EngineException(EngineError.UnsupportedProfile, "M2M100 requires a Maomi F32 safetensors export.", "maomi_m2m100_profile");
            if (!BitConverter.IsLittleEndian)
                throw new EngineException(EngineError.UnsupportedEndian, "M2M100 requires a little-endian host.", "endianness");

            var config = context.ReadCompanionFile("config.json", 8192, ct);
            bool original = Convert.ToHexStringLower(SHA256.HashData(config.Span)) ==
                "26fd3989cea6037d432c480f5181d05c088a613394d0361edc6605a6a1058715";
            ExportIdentity identity = original ? Small : ReadConfig(config);
            var specs = BuildSchema(identity);
            if (original) specs.RemoveAll(spec => spec.Digest.Length != 0);
            if (!context.Document.HasCompleteTensorRanges || context.Document.Tensors.Count != specs.Count)
                throw SchemaError("tensors", "Unexpected M2M100 tensor count or incomplete tensor directory.");

            var byName = context.Document.Tensors.ToDictionary(tensor => tensor.Name, StringComparer.Ordinal);
            var bindings = new GgufTensorInfo[specs.Count];
            ulong neuralParameters = 0;
            for (int slot = 0; slot < bindings.Length; slot++)
            {
                ct.ThrowIfCancellationRequested();
                TensorSpec spec = specs[slot];
                ulong elements = spec.Dimensions.Aggregate(1UL, (product, dimension) => checked(product * dimension));
                ulong bytes = checked(elements * (spec.Dtype == "F32" ? 4UL : 1UL));
                if (!byName.TryGetValue(spec.Name, out var tensor) || tensor.SourceDtype != spec.Dtype ||
                    tensor.ByteLength != bytes || !tensor.Dimensions.SequenceEqual(spec.Dimensions))
                    throw SchemaError(spec.Name, "M2M100 tensor name, dtype or dimensions do not match the export profile.");

                bindings[slot] = tensor;
                if (spec.Digest.Length != 0) VerifyAuxiliary(context, tensor, spec.Digest, ct);
                else neuralParameters += elements;
            }

            if (neuralParameters != identity.NeuralParameterCount)
                throw SchemaError("tensors", "Unexpected M2M100 neural parameter count.");
            if (original)
            {
                context.VerifyCompanion(SentencePieceFile, ct);
                context.VerifyCompanion(VocabularyFile, ct);
                context.VerifyFileSha256(Small.SourceDigest, ct);
            }
            bool compact = packDecoder && context.Kernels.Mode == Execution.CpuKernelMode.Avx2 && context.Kernels.UsesFma;
            bool filter = compact && batchVocabulary && adapter.FilterVocabulary &&
                VocabularyFilter.StorageBytes(HiddenSize, VocabularySize) != 0;
            return new(identity, bindings, compact, compact && batchVocabulary, filter)
                { IsOriginal = original, Adapter = adapter };
        }
        catch (EngineException error)
        {
            context.Diagnostics.Add(error.Code, error.ObjectName ?? "maomi_m2m100_profile", error.Offset, error.Message);
            return null;
        }
    }

    private static ExportIdentity ReadConfig(ReadOnlyMemory<byte> bytes)
    {
        try
        {
            using var config = JsonDocument.Parse(bytes, new JsonDocumentOptions { MaxDepth = 8 });
            JsonElement root = config.RootElement;
            RejectDuplicates(root, "config.json");
            if (!root.TryGetProperty("maomi_m2m100_profile", out JsonElement header))
                throw new EngineException(EngineError.UnsupportedProfile,
                    "Use a Maomi M2M100 F32 export with a versioned maomi_m2m100_profile.", "maomi_m2m100_profile");
            RejectDuplicates(header, "maomi_m2m100_profile");
            ExportIdentity? identity = ReadString(header, "id") switch
            {
                "m2m100-418m" => Large,
                "small100" => Small,
                _ => null
            };
            if (identity is null || header.EnumerateObject().Count() != 6 ||
                !MatchesInteger(header, "version", 1) || ReadString(header, "precision") != "F32" ||
                ReadString(header, "source_repo") != identity.Repository ||
                ReadString(header, "source_revision") != identity.Revision ||
                ReadString(header, "source_sha256") != identity.SourceDigest)
                throw new EngineException(EngineError.UnsupportedProfile, "Unrecognized M2M100 F32 export identity.", "maomi_m2m100_profile");

            foreach (var field in root.EnumerateObject())
            {
                if (field.Name is not ("_name_or_path" or "activation_dropout" or "activation_function" or "architectures"
                    or "attention_dropout" or "bos_token_id" or "d_model" or "decoder_attention_heads" or "decoder_ffn_dim"
                    or "decoder_layerdrop" or "decoder_layers" or "decoder_start_token_id" or "dropout" or "early_stopping"
                    or "encoder_attention_heads" or "encoder_ffn_dim" or "encoder_layerdrop" or "encoder_layers"
                    or "eos_token_id" or "gradient_checkpointing" or "init_std" or "is_encoder_decoder"
                    or "maomi_m2m100_profile" or "max_length" or "max_position_embeddings" or "model_type" or "num_beams"
                    or "num_hidden_layers" or "pad_token_id" or "scale_embedding" or "tie_word_embeddings" or "torch_dtype"
                    or "transformers_version" or "use_cache" or "vocab_size"))
                    throw SchemaError(field.Name, "Unsupported option in the M2M100 export configuration.");
            }

            Require(ReadString(root, "model_type") == "m2m_100", "model_type");
            Require(root.TryGetProperty("architectures", out var architectures) && architectures.ValueKind == JsonValueKind.Array &&
                architectures.GetArrayLength() == 1 && architectures[0].ValueKind == JsonValueKind.String &&
                architectures[0].GetString() == "M2M100ForConditionalGeneration", "architectures");
            Require(ReadString(root, "activation_function") == "relu", "activation_function");
            foreach (var (field, value) in new (string, int)[]
            {
                ("d_model", HiddenSize), ("vocab_size", VocabularySize), ("encoder_layers", EncoderLayers),
                ("decoder_layers", identity.DecoderLayers), ("num_hidden_layers", EncoderLayers),
                ("encoder_attention_heads", AttentionHeads), ("decoder_attention_heads", AttentionHeads),
                ("encoder_ffn_dim", FeedForwardSize), ("decoder_ffn_dim", FeedForwardSize),
                ("max_position_embeddings", MaximumPositions), ("bos_token_id", BeginningId), ("pad_token_id", PaddingId),
                ("eos_token_id", EndId), ("decoder_start_token_id", DecoderStartId)
            })
                Require(MatchesInteger(root, field, value), field);

            foreach (string field in new[] { "is_encoder_decoder", "scale_embedding", "use_cache" })
                Require(root.TryGetProperty(field, out var setting) && setting.ValueKind == JsonValueKind.True, field);
            // The pinned Transformers configs default to tied embeddings when the flag is omitted.
            Require(!root.TryGetProperty("tie_word_embeddings", out var tied) || tied.ValueKind == JsonValueKind.True, "tie_word_embeddings");
            Require(!root.TryGetProperty("torch_dtype", out _) || ReadString(root, "torch_dtype") == "float32", "torch_dtype");
            return identity;
        }
        catch (Exception error) when (error is JsonException or InvalidOperationException)
        {
            throw new EngineException(EngineError.InvalidModelSchema, "Invalid M2M100 export configuration JSON.", "config.json", innerException: error);
        }
    }

    private static void RejectDuplicates(JsonElement value, string name)
    {
        if (value.ValueKind != JsonValueKind.Object)
            throw SchemaError(name, "Expected a JSON object in the M2M100 export configuration.");
        HashSet<string> keys = new(StringComparer.Ordinal);
        foreach (var field in value.EnumerateObject())
            if (!keys.Add(field.Name))
                throw SchemaError(name, "Duplicate field in the M2M100 export configuration.");
    }

    private static string? ReadString(JsonElement parent, string field) =>
        parent.TryGetProperty(field, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;

    private static bool MatchesInteger(JsonElement parent, string field, int expected) =>
        parent.TryGetProperty(field, out var value) && value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out int number) && number == expected;

    private static void Require(bool valid, string field)
    {
        if (!valid)
            throw SchemaError(field, "Unexpected M2M100 export configuration value.");
    }

    private static List<TensorSpec> BuildSchema(ExportIdentity identity)
    {
        var result = new List<TensorSpec>(identity.DecoderLayers == 12 ? 513 : 279);
        result.AddRange(SharedAuxiliary);
        result.Add(new("maomi.tokenizer.specials_json", "I8", [(ulong)identity.SpecialsLength], identity.SpecialsDigest));
        result.Add(new("model.shared.weight", "F32", [HiddenSize, VocabularySize]));
        AddStack("encoder", EncoderLayers, false);
        AddStack("decoder", identity.DecoderLayers, true);
        return result;

        void AddStack(string side, int layers, bool crossAttention)
        {
            string prefix = "model." + side;
            for (int index = 0; index < layers; index++)
            {
                string layer = $"{prefix}.layers.{index}.";
                AddAttention(layer + "self_attn");
                if (crossAttention) AddAttention(layer + "encoder_attn");
                AddLinear(layer + "fc1", HiddenSize, FeedForwardSize);
                AddLinear(layer + "fc2", FeedForwardSize, HiddenSize);
                AddNorm(layer + "final_layer_norm");
            }
            AddNorm(prefix + ".layer_norm");
        }

        void AddAttention(string prefix)
        {
            AddLinear(prefix + ".q_proj", HiddenSize, HiddenSize);
            AddLinear(prefix + ".k_proj", HiddenSize, HiddenSize);
            AddLinear(prefix + ".v_proj", HiddenSize, HiddenSize);
            AddLinear(prefix + ".out_proj", HiddenSize, HiddenSize);
            AddNorm(prefix + "_layer_norm");
        }

        void AddLinear(string prefix, ulong columns, ulong rows)
        {
            // Core safetensors bindings put the contiguous input dimension first.
            result.Add(new(prefix + ".weight", "F32", [columns, rows]));
            result.Add(new(prefix + ".bias", "F32", [rows]));
        }

        void AddNorm(string prefix)
        {
            result.Add(new(prefix + ".weight", "F32", [HiddenSize]));
            result.Add(new(prefix + ".bias", "F32", [HiddenSize]));
        }
    }

    private static void VerifyAuxiliary(ModelValidationContext context, GgufTensorInfo tensor, string digest, CancellationToken ct)
    {
        byte[] buffer = new byte[64 * 1024];
        long length = checked((long)tensor.ByteLength!.Value);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        for (long offset = 0; offset < length;)
        {
            int count = (int)Math.Min(buffer.Length, length - offset);
            Span<byte> chunk = buffer.AsSpan(0, count);
            context.ReadTensorBytes(tensor, offset, chunk, ct);
            hash.AppendData(chunk);
            offset += count;
        }
        if (Convert.ToHexStringLower(hash.GetHashAndReset()) != digest)
            throw SchemaError(tensor.Name, "M2M100 auxiliary SHA-256 does not match the export profile.");
    }

    internal static EngineException SchemaError(string name, string description) => new(EngineError.InvalidModelSchema, description, name);
}
