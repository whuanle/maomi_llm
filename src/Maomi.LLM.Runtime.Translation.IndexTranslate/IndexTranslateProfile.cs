using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

internal sealed class IndexTranslateProfile : ValidatedModelProfile
{
    internal const int VocabularySize = 248320, BaseVocabulary = 248044, EffectiveSpellings = 248077;
    internal const int MaximumPromptTokens = 512, MaximumNewTokens = 160, MaximumRawBytes = 65536, MaximumNormalizedBytes = 262144;
    internal const string ModelDigest = "8101f43f927c614d8e8db09819a7d5c76c55589b9245d8c6df05950fa34d0685";
    internal const string ManifestDigest = "db1b9a372dddedf6ba8d9e2c9d6ec3fc0fd9e8ece25c8132ab8fe092759301cc";
    internal const string ConfigDigest = "ca28c0d8123a4405ec3b3f48e2501c5220309ae35a9b865780e0f1851f883790";
    // The upstream checkpoint also contains 297 visual and 15 MTP tensors. Only the 320 text tensors are bound.
    // Covers tokenizer JSON/DOM overlap, 248077 token strings/byte fragments, rank dictionary
    // and its construction vocabulary, NFC/category tables, all 12 auxiliary copies and positions.
    // Neural tensors remain mapped. No session workspace is admitted by this foundation.
    // Two 32-token templates include six full KV layers and 18 sets of QKV/A/B.
    private const ulong TemplateAllowance = 29UL * 1024 * 1024;
    internal const ulong ConstantAllowance = 512UL * 1024 * 1024 + TemplateAllowance;
    internal const ulong ConstructionAllowance = ConstantAllowance - TemplateAllowance -
        IndexTranslateStatePool.Capacity * IndexTranslateStatePool.Allowance;
    private readonly Dictionary<string, int> _slots;
    internal static readonly ModelCompanion TokenizerFile = new("tokenizer.json", 12807196,
        "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927");
    internal static readonly ModelCompanion TokenizerConfig = new("tokenizer_config.json", 16712,
        "e611fbccc7c29ef3b1cafb1cb7ea548d189968632901d678fd62be68c47885de");
    internal bool IsOriginal { get; private init; }
    internal TranslationEncoding EncodingKind { get; }
    public override string ProfileName => EncodingKind == TranslationEncoding.Bf16
        ? "index-translate-2b-text-bf16" : "index-translate-2b-text-" + EncodingKind.ToString().ToLowerInvariant();

    private IndexTranslateProfile(TranslationEncoding encoding, GgufTensorInfo[] bindings) : base(bindings, ConstantAllowance, 0)
    {
        EncodingKind = encoding;
        _slots = new(bindings.Length, StringComparer.Ordinal);
        for (int i = 0; i < bindings.Length; i++) _slots.Add(bindings[i].Name, i);
    }
    internal int Slot(string name) => _slots[name];
    internal static JsonDocument Expected()
    {
        using var stream=typeof(IndexTranslateProfile).Assembly.GetManifestResourceStream("Maomi.LLM.Runtime.Translation.IndexTranslate.closed-config.json")!;
        if(stream.Length!=46947 || Convert.ToHexStringLower(SHA256.HashData(stream))!=ConfigDigest)throw Error("embedded-config","Authoritative embedded configuration identity mismatch.");
        stream.Position=0;
        return JsonDocument.Parse(stream,new JsonDocumentOptions{MaxDepth=16});
    }

    internal static IndexTranslateProfile? Validate(ModelValidationContext context, CancellationToken ct)
    {
        try
        {
            ct.ThrowIfCancellationRequested();
            if (!BitConverter.IsLittleEndian) throw new EngineException(EngineError.UnsupportedEndian, "Little endian is required.", "endianness");
            if (context.Document.FileFormat == ModelFileFormat.Safetensors &&
                context.Document.Tensors.Count == 632)
            {
                var original = TranslationWeights.BindOriginal(context,
                    "ed1c1723241f23f7f4e23430759cbd7dcfb4103cbdfe052bfe7626b57c2615b4",
                    "2f499211fe352913464be69365e2e5724f913051efb3ae2b6fd0fa617a4c0b60",
                    320, "model.language_model.", ct, TokenizerFile, TokenizerConfig);
                return new(TranslationEncoding.Bf16, original) { IsOriginal = true };
            }
            var encoding = TranslationWeights.Read(context, "maomiindextranslate", 65536, 128 * 1024,
                ct, out var config, out var manifest);
            ValidateConfig(config, ct);
            if (Digest(manifest.Span) != ManifestDigest) throw Error("export-manifest.json", "Unrecognized complete export manifest.");
            using var expected = Expected();
            var contract = expected.RootElement.GetProperty("maomi_indextranslate");
            if (!context.Document.HasCompleteTensorRanges || context.Document.Tensors.Count != 332) throw Error("tensors", "Exactly 320 neural and 12 auxiliary tensors are required.");
            var byName = new Dictionary<string, GgufTensorInfo>(StringComparer.Ordinal);
            foreach (var t in context.Document.Tensors) if (!byName.TryAdd(t.Name, t)) throw Error(t.Name, "Duplicate tensor.");
            var bindings = new GgufTensorInfo[332];
            int slot = 0, neuralCount = 0;
            ulong parameters = 0;
            foreach (var section in new[] { "neuralTensorSchema", "auxiliarySchema" })
                foreach (var spec in contract.GetProperty(section).EnumerateObject())
                {
                    ct.ThrowIfCancellationRequested();
                    var v = spec.Value;
                    ulong[] dims = v.GetProperty("shape").EnumerateArray().Select(x => x.GetUInt64()).Reverse().ToArray();
                    if (!byName.TryGetValue(spec.Name, out var t) || !TranslationWeights.Matches(t, encoding,
                        v.GetProperty("dtype").GetString()!, v.GetProperty("bytes").GetUInt64(), dims))
                        throw Error(spec.Name, "Tensor name, dtype, shape or byte length differs from the closed schema.");
                    bindings[slot++] = t;
                    if (section == "neuralTensorSchema") { neuralCount++; parameters += dims.Aggregate(1UL, (a,b) => checked(a*b)); }
                }
            if (slot != 332 || neuralCount != 320 || parameters != 1881825088UL) throw Error("tensors", "Unexpected unique neural parameter count.");
            byte[] buffer = new byte[65536];
            foreach (var spec in contract.GetProperty("auxiliarySchema").EnumerateObject())
            {
                var t = byName[spec.Name];
                using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
                long length = checked((long)t.ByteLength!.Value);
                for (long at = 0; at < length;)
                {
                    ct.ThrowIfCancellationRequested();
                    int n = (int)Math.Min(buffer.Length, length-at);
                    context.ReadTensorBytes(t, at, buffer.AsSpan(0,n), ct);
                    hash.AppendData(buffer.AsSpan(0,n)); at += n;
                }
                if (Convert.ToHexStringLower(hash.GetHashAndReset()) != spec.Value.GetProperty("sha256").GetString()) throw Error(spec.Name, "Auxiliary SHA256 mismatch.");
            }
            // Always verify, including Inspect and hosts that omit ExpectedModelSha256.
            // Called last so malformed configs/schemas/auxiliaries fail before a whole-weight scan.
            var (digest, expectedBytes) = encoding switch
            {
                TranslationEncoding.Bf16 => (ModelDigest, 3784288758L),
                TranslationEncoding.Q8_0 => ("2c6e19cf82c601c84214b17f9aceba716609e81aa1830502a95e8934e7d2c876", 2021803360L),
                TranslationEncoding.Q4_K => ("f57e3d26e1ee68afd8147aeaafb7669244af5b7eaa1a106a2d4f4b55d9303260", 1081165152L),
                TranslationEncoding.Q4_K_M => ("93124cf7183c3a650aa1fb0b4198267c0e9a114e7538c0834c3e0605a0aa2f55", 1350149472L),
                _ => throw Error("format", "Unknown IndexTranslate layout.")
            };
            var integrity = context.VerifyFileSha256(digest, ct);
            if (integrity.Bytes != expectedBytes) throw Error("model", "Unexpected complete model byte length.");
            ct.ThrowIfCancellationRequested();
            return new(encoding, bindings);
        }
        catch (EngineException ex) { context.Diagnostics.Add(ex.Code, ex.ObjectName ?? "indextranslate", ex.Offset, ex.Message); return null; }
    }

    internal static void ValidateConfig(ReadOnlyMemory<byte> bytes, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (bytes.Length > 65536) throw Error("config.json", "Configuration exceeds 65536 bytes.");
        try
        {
            using var actual = JsonDocument.Parse(bytes, new JsonDocumentOptions { MaxDepth = 16 });
            using var expected = Expected();
            Compare(actual.RootElement, expected.RootElement, "config.json", ct);
        }
        catch (Exception e) when (e is JsonException or InvalidOperationException or FormatException or OverflowException)
        { throw new EngineException(EngineError.InvalidModelSchema, "Invalid closed configuration JSON.", "config.json", innerException:e); }
    }
    private static void Compare(JsonElement a, JsonElement b, string path, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        if (a.ValueKind != b.ValueKind) throw Error(path, "Configuration kind differs.");
        switch (b.ValueKind)
        {
            case JsonValueKind.Object:
                var seen = new HashSet<string>(StringComparer.Ordinal);
                foreach (var f in a.EnumerateObject())
                {
                    if (!seen.Add(f.Name) || !b.TryGetProperty(f.Name,out var value)) throw Error(path+"."+f.Name, "Duplicate or extra configuration field.");
                    Compare(f.Value,value,path+"."+f.Name,ct);
                }
                if (seen.Count != b.EnumerateObject().Count()) throw Error(path,"Missing configuration field.");
                break;
            case JsonValueKind.Array:
                if (a.GetArrayLength()!=b.GetArrayLength()) throw Error(path,"Configuration array length differs.");
                for(int i=0;i<b.GetArrayLength();i++) Compare(a[i],b[i],path+"[]",ct);
                break;
            case JsonValueKind.Number:
                if (!ExactJsonNumber.Equal(a,b,ct)) throw Error(path,"Configuration exact integer/decimal value differs.");
                break;
            case JsonValueKind.String:
                if(a.GetString()!=b.GetString()) throw Error(path,"Configuration string differs.");
                break;
        }
    }
    internal static string Digest(ReadOnlySpan<byte> bytes) => Convert.ToHexStringLower(SHA256.HashData(bytes));
    internal static EngineException Error(string name,string message) => new(EngineError.InvalidModelSchema,message,name);
}
