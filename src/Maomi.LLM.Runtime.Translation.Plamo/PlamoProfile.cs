using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

internal sealed class PlamoProfile : ValidatedModelProfile
{
    internal const int HiddenSize = 1536, Layers = 16, QueryHeads = 16, KvHeads = 1, HeadWidth = 128;
    internal const int FeedForwardSize = 6144, VocabularySize = 107520, PositionRows = 672;
    internal const int MaximumPromptTokens = 512, MaximumNewTokens = 160, MaximumRawBytes = 65536;
    internal const int MaximumNormalizedBytes = 262144, BeginningId = 1, EndId = 1, PaddingId = 3;
    internal const int MaximumConfigBytes = 65536;
    internal const ulong NeuralParameterCount = 890344960;
    internal const string ModelDigest = "2443d2d7ce62aa0353f692e42bc128e72596cda3d99cabb9afbf2b9b0ac698fc";
    internal const string ManifestDigest = "b121da98989c8d6f2e7a96212198cf6a557100277f86a360b7a0e5e9854664fc";
    // Conservative peak allowance: 3.53 MB JSONL bytes and their UTF16 reader string,
    // 107520 token strings, per-line JSON parser overlap, scalar-trie dictionaries and
    // List growth/rehash overlap, int32 costs/byte maps and six fixed RoPE arrays.
    // No neural tensor is expanded to F32; the profile retains only tensor/slot metadata.
    // Two 32-token templates need at most 1 MiB of KV plus array headers.
    internal const ulong ConstantAllowance = (256 + 2) * 1024 * 1024;
    private readonly Dictionary<string, int> _slots;
    internal static readonly (string Name, string Digest)[] Auxiliary =
    [
        ("maomi.prompt_profile_json", "ac944137886693cc91e1e734a57036a081707e08e2371ed4b05d0d2af5a1d61f"),
        ("maomi.prompt_template_utf8", "633ae24b5166d2c958d9b0a39523f2cc5bd6832752ec2ab0285793cab6415323"),
        ("maomi.rope.global.cos", "6b713fcb97a46fd677cfb25908d99ac8df4cdd8078e60a913906b79547b6c689"),
        ("maomi.rope.global.inv_freq", "8240ea496f2edefccddb4407fad06b3daab73959b44789559e8d80ca618fedeb"),
        ("maomi.rope.global.sin", "e76c3356098d127ca6f567de581deb660cadc44f50fd2cf74f27b1eb10675da3"),
        ("maomi.rope.local.cos", "f271a81e9634ad32c7059b6152b1decce68280a015717726ef300c3c3705b55e"),
        ("maomi.rope.local.inv_freq", "4b659c349432de9f79dd9cb4ee360c56e20be3809e01d4bbccbf2ebeae925c3d"),
        ("maomi.rope.local.sin", "7020138f5f69fc08d1e4fe81be58244906d51747aee3147e3c46c16547e73c05"),
        ("maomi.tokenizer.costs_i32", "e0d74e18f18b7aa059826c7e4ccc29c48b6b937e24697df5917db87bca25437a"),
        ("maomi.tokenizer.effective_json", "140f014ad09a55f2eccfae2ca234a8499b5505e69d95fa5cece15919b1067c1f"),
        ("maomi.tokenizer.vocab_jsonl", "bdce9e430e65931b28c56de2054f52b4cf8ed59b322db125e016d724d06dbb0e")
    ];

    internal static readonly ModelCompanion TokenizerFile = new("tokenizer.jsonl", 3526723,
        "bdce9e430e65931b28c56de2054f52b4cf8ed59b322db125e016d724d06dbb0e");
    internal bool IsOriginal { get; private init; }
    internal TranslationEncoding EncodingKind { get; }
    public override string ProfileName => EncodingKind == TranslationEncoding.Bf16
        ? "plamo-3-translate-0.8b" : "plamo-3-translate-0.8b-" + EncodingKind.ToString().ToLowerInvariant();

    private PlamoProfile(TranslationEncoding encoding, GgufTensorInfo[] tensors) : base(tensors, ConstantAllowance, 0)
    {
        EncodingKind = encoding;
        _slots = new(tensors.Length, StringComparer.Ordinal);
        for (int i = 0; i < tensors.Length; i++) _slots.Add(tensors[i].Name, i);
    }
    internal int Slot(string name) => _slots[name];

    internal static PlamoProfile? Validate(ModelValidationContext context, CancellationToken ct)
    {
        try
        {
            ct.ThrowIfCancellationRequested();
            if (!BitConverter.IsLittleEndian)
                throw new EngineException(EngineError.UnsupportedEndian, "Plamo requires little endian.", "endianness");
            if (context.Document.FileFormat == ModelFileFormat.Safetensors &&
                context.Document.Tensors.Count == 163)
            {
                var original = TranslationWeights.BindOriginal(context,
                    "b825929ff52a9b94f911df21622cde1a2edf0a71c0710ab06b0dc60c83cacbd0",
                    "7c9f0066d166c075bdbe83ada3d444e08bd7a6ee3f345f47a1f3c442aa6898c5",
                    163, "", ct, TokenizerFile);
                return new(TranslationEncoding.Bf16, original) { IsOriginal = true };
            }
            var encoding = TranslationWeights.Read(context, "maomiplamo", MaximumConfigBytes, 256 * 1024,
                ct, out var config, out var manifestBytes);
            ValidateConfig(config, ct);
            if (Digest(manifestBytes.Span) != ManifestDigest)
                throw SchemaError("export-manifest.json", "Unrecognized Plamo export manifest SHA-256.");
            using var manifest = JsonDocument.Parse(manifestBytes, new JsonDocumentOptions { MaxDepth = 16 });
            JsonElement neural = manifest.RootElement.GetProperty("neuralTensors");
            var specs = neural.EnumerateObject().Concat(manifest.RootElement.GetProperty("auxiliaries").EnumerateObject());
            if (!context.Document.HasCompleteTensorRanges || context.Document.Tensors.Count != 174)
                throw SchemaError("tensors", "Expected exactly 163 neural and eleven auxiliary tensors.");
            var byName = new Dictionary<string, GgufTensorInfo>(StringComparer.Ordinal);
            foreach (var tensor in context.Document.Tensors)
                if (!byName.TryAdd(tensor.Name, tensor)) throw SchemaError(tensor.Name, "Duplicate tensor.");
            var bindings = new GgufTensorInfo[174];
            int slot = 0, neuralCount = 0;
            ulong neuralElements = 0;
            foreach (var spec in specs)
            {
                ct.ThrowIfCancellationRequested();
                var value = spec.Value;
                ulong[] dimensions = value.GetProperty("shape").EnumerateArray().Select(x => x.GetUInt64()).Reverse().ToArray();
                string dtype = value.GetProperty("dtype").GetString()!;
                if (!byName.TryGetValue(spec.Name, out var tensor) || !TranslationWeights.Matches(tensor, encoding, dtype,
                    value.GetProperty("bytes").GetUInt64(), dimensions))
                    throw SchemaError(spec.Name, "Unexpected Plamo tensor name, dtype, bytes or Core dimensions.");
                bindings[slot++] = tensor;
                if (dtype == "BF16")
                {
                    neuralCount++;
                    neuralElements = checked(neuralElements + dimensions.Aggregate(1UL, (a, b) => checked(a * b)));
                }
            }
            if (slot != 174 || neuralCount != 163 || neuralElements != NeuralParameterCount)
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
                    throw SchemaError(aux.Name, "Plamo auxiliary SHA-256 mismatch.");
            }
            ct.ThrowIfCancellationRequested();
            return new(encoding, bindings);
        }
        catch (EngineException error)
        {
            context.Diagnostics.Add(error.Code, error.ObjectName ?? "maomi_plamo_profile", error.Offset, error.Message);
            return null;
        }
    }

    internal static void ValidateConfig(ReadOnlyMemory<byte> bytes, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (bytes.Length > MaximumConfigBytes)
            throw SchemaError("config.json", "Plamo configuration exceeds the closed 65536-byte bound.");
        try
        {
            using var actual = JsonDocument.Parse(bytes, new JsonDocumentOptions { MaxDepth = 32 });
            using var stream = typeof(PlamoProfile).Assembly.GetManifestResourceStream("Maomi.LLM.Runtime.Translation.Plamo.closed-config.json")!;
            using var expected = JsonDocument.Parse(stream, new JsonDocumentOptions { MaxDepth = 32 });
            Compare(actual.RootElement, expected.RootElement, "config.json", ct);
        }
        catch (Exception error) when (error is JsonException or InvalidOperationException or FormatException)
        {
            throw new EngineException(EngineError.InvalidModelSchema, "Invalid Plamo configuration JSON.", "config.json", innerException: error);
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


