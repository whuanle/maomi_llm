using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

internal sealed class HunyuanProfile : ValidatedModelProfile
{
    internal const int HiddenSize = 2048, Layers = 32, QueryHeads = 16, KvHeads = 4, HeadWidth = 128;
    internal const int FeedForwardSize = 6144, VocabularySize = 120818, PositionRows = 672;
    internal const int MaximumPromptTokens = 512, MaximumNewTokens = 160, MaximumRawBytes = 65536;
    internal const int MaximumNormalizedBytes = 262144, BeginningId = 120000, EndId = 120020, PaddingId = 120002;
    internal const int MaximumConfigBytes = 8192;
    internal const ulong NeuralParameterCount = 1791080448;
    internal const string ModelDigest = "487d821908d88bb41a4c940cd4695b791ecd92430b0600a1a3a0dcf321266cbb";
    internal const string ManifestDigest = "1d0308f986300d7385c5c5eaa9882e9b7135ccb07d4690e3ac699065ebb93ada";
    // Includes the 9.6 MB source bytes, bounded JSON DOM/parser temporaries, all strings,
    // vocabulary/merge maps, byte decode tables, ranges, RoPE and construction overlap.
    // Two 32-token templates need at most 8 MiB of KV plus array headers.
    internal const ulong ConstantAllowance = (192 + 9) * 1024 * 1024;
    private readonly Dictionary<string, int> _slots;
    internal static readonly (string Name, string Digest)[] Auxiliary =
    [
        ("maomi.prompt_profile_json", "b5bfa55ef41c228203186baf5fb36ffbf92c8d46dab87f450eadae749185a166"),
        ("maomi.rope.cos", "96c26a097fe099ddfa74a40e7a1d01a31f24bff410088050ed0fddedf9c83f72"),
        ("maomi.rope.inv_freq", "fb848783e4523a7300eb0834a82ed2ca056077d5a032d4e359e2bf47f70f9b61"),
        ("maomi.rope.sin", "3d04a29514389ba2065476427e9438e688c898a96bdf0f3f54d479d8cc7328e9"),
        ("maomi.tokenizer.backend_json", "2c776c1ea7804dbbfee3a08a054b55970fd3956a4c9882481dfb2662eead7edf"),
        ("maomi.tokenizer.unicode_categories_json", "90f91034a867ee40a6bb1fb8ea557b64b578a731591fc4a31264147f8de4f4e1")
    ];

    internal static readonly ModelCompanion TokenizerFile = new("tokenizer.json", 9527287,
        "b475bbef1b0b2fd57dcb865332b546475bd1ede2deb3bb91bafd0c047a8a530a");
    internal bool IsOriginal { get; private init; }
    internal TranslationEncoding EncodingKind { get; }
    public override string ProfileName => EncodingKind == TranslationEncoding.Bf16
        ? "hy-mt3-1.8b" : "hy-mt3-1.8b-" + EncodingKind.ToString().ToLowerInvariant();

    private HunyuanProfile(TranslationEncoding encoding, GgufTensorInfo[] tensors) : base(tensors, ConstantAllowance, 0)
    {
        EncodingKind = encoding;
        _slots = new(tensors.Length, StringComparer.Ordinal);
        for (int i = 0; i < tensors.Length; i++) _slots.Add(tensors[i].Name, i);
    }
    internal int Slot(string name) => _slots[name];

    internal static HunyuanProfile? Validate(ModelValidationContext context, CancellationToken ct)
    {
        try
        {
            ct.ThrowIfCancellationRequested();
            if (!BitConverter.IsLittleEndian)
                throw new EngineException(EngineError.UnsupportedEndian, "Hunyuan requires little endian.", "endianness");
            if (context.Document.FileFormat == ModelFileFormat.Safetensors &&
                context.Document.Tensors.Count == 354)
            {
                var original = TranslationWeights.BindOriginal(context,
                    "478ada4b2ad7673c55fb76c1fa2501a2751bf55d545c32807275e3198428f0f6",
                    "60f9eeed302c887606f4fee9e96a3113b751123a5132651fdcfd39f2a82bf9f6",
                    354, "", ct, TokenizerFile);
                return new(TranslationEncoding.Bf16, original) { IsOriginal = true };
            }
            var encoding = TranslationWeights.Read(context, "maomihunyuan", MaximumConfigBytes, 256 * 1024,
                ct, out var config, out var manifestBytes);
            ValidateConfig(config, ct);
            if (Digest(manifestBytes.Span) != ManifestDigest)
                throw SchemaError("export-manifest.json", "Unrecognized Hunyuan export manifest SHA-256.");
            using var manifest = JsonDocument.Parse(manifestBytes, new JsonDocumentOptions { MaxDepth = 16 });
            JsonElement specs = manifest.RootElement.GetProperty("tensors");
            if (!context.Document.HasCompleteTensorRanges || context.Document.Tensors.Count != 360)
                throw SchemaError("tensors", "Expected exactly 354 neural and six auxiliary tensors.");
            var byName = new Dictionary<string, GgufTensorInfo>(StringComparer.Ordinal);
            foreach (var tensor in context.Document.Tensors)
                if (!byName.TryAdd(tensor.Name, tensor)) throw SchemaError(tensor.Name, "Duplicate tensor.");
            var bindings = new GgufTensorInfo[360];
            int slot = 0, neuralCount = 0;
            ulong neuralElements = 0;
            foreach (var spec in specs.EnumerateObject())
            {
                ct.ThrowIfCancellationRequested();
                var value = spec.Value;
                ulong[] dimensions = value.GetProperty("shape").EnumerateArray().Select(x => x.GetUInt64()).Reverse().ToArray();
                string dtype = value.GetProperty("dtype").GetString()!;
                if (!byName.TryGetValue(spec.Name, out var tensor) || !TranslationWeights.Matches(tensor, encoding, dtype,
                    value.GetProperty("bytes").GetUInt64(), dimensions))
                    throw SchemaError(spec.Name, "Unexpected Hunyuan tensor name, dtype, bytes or Core dimensions.");
                bindings[slot++] = tensor;
                if (dtype == "BF16")
                {
                    neuralCount++;
                    neuralElements = checked(neuralElements + dimensions.Aggregate(1UL, (a, b) => checked(a * b)));
                }
            }
            if (slot != 360 || neuralCount != 354 || neuralElements != NeuralParameterCount)
                throw SchemaError("tensors", "Unexpected unique neural tensor/element count.");
            // A single reusable bounded buffer; tokenizer JSON is never parsed or retained here.
            byte[] buffer = new byte[65536];
            foreach (var aux in Auxiliary)
            {
                var tensor = byName[aux.Name];
                using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                long length = checked((long)tensor.ByteLength!.Value);
                for (long offset = 0; offset < length;)
                {
                    int count = (int)Math.Min(buffer.Length, length - offset);
                    context.ReadTensorBytes(tensor, offset, buffer.AsSpan(0, count), ct);
                    hash.AppendData(buffer.AsSpan(0, count));
                    offset += count;
                }
                if (Convert.ToHexStringLower(hash.GetHashAndReset()) != aux.Digest)
                    throw SchemaError(aux.Name, "Hunyuan auxiliary SHA-256 mismatch.");
            }
            ct.ThrowIfCancellationRequested();
            return new(encoding, bindings);
        }
        catch (EngineException error)
        {
            context.Diagnostics.Add(error.Code, error.ObjectName ?? "maomi_hunyuan_profile", error.Offset, error.Message);
            return null;
        }
    }

    internal static void ValidateConfig(ReadOnlyMemory<byte> bytes, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (bytes.Length > MaximumConfigBytes)
            throw SchemaError("config.json", "Hunyuan configuration exceeds the closed 8192-byte bound.");
        try
        {
            using var actual = JsonDocument.Parse(bytes, new JsonDocumentOptions { MaxDepth = 8 });
            using var stream = typeof(HunyuanProfile).Assembly.GetManifestResourceStream("Maomi.LLM.Runtime.Translation.Hunyuan.closed-config.json")!;
            using var expected = JsonDocument.Parse(stream, new JsonDocumentOptions { MaxDepth = 8 });
            Compare(actual.RootElement, expected.RootElement, "config.json", ct);
        }
        catch (Exception error) when (error is JsonException or InvalidOperationException or FormatException)
        {
            throw new EngineException(EngineError.InvalidModelSchema, "Invalid Hunyuan configuration JSON.", "config.json", innerException: error);
        }
    }

    // Closed semantic comparison accepts whitespace/property order and equivalent JSON numbers;
    // rejects duplicates at every level, missing fields, extra fields and all changed effective values.
    private static void Compare(JsonElement actual, JsonElement expected, string path, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (actual.ValueKind != expected.ValueKind) throw SchemaError(path, "Unexpected configuration type.");
        switch (expected.ValueKind)
        {
            case JsonValueKind.Object:
                var seen = new HashSet<string>(StringComparer.Ordinal);
                foreach (var field in actual.EnumerateObject())
                {
                    if (!seen.Add(field.Name) || !expected.TryGetProperty(field.Name, out var wanted))
                        throw SchemaError(path + "." + field.Name, "Duplicate or unsupported configuration option.");
                    Compare(field.Value, wanted, path + "." + field.Name, ct);
                }
                if (seen.Count != expected.EnumerateObject().Count()) throw SchemaError(path, "Missing configuration option.");
                break;
            case JsonValueKind.Array:
                if (actual.GetArrayLength() != expected.GetArrayLength()) throw SchemaError(path, "Unexpected configuration array size.");
                for (int i = 0; i < expected.GetArrayLength(); i++) Compare(actual[i], expected[i], path, ct);
                break;
            case JsonValueKind.Number:
                if (!ExactJsonNumber.Equal(actual, expected, ct)) throw SchemaError(path, "Unsupported configuration value.");
                break;
            case JsonValueKind.String:
                if (actual.GetString() != expected.GetString()) throw SchemaError(path, "Unsupported configuration value.");
                break;
        }
    }

    internal static string Digest(ReadOnlySpan<byte> bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));
    internal static EngineException SchemaError(string name, string message) => new(EngineError.InvalidModelSchema, message, name);
}
