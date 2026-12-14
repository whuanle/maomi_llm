using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Decision;

public sealed record DecisionTensorSpec(string Name, uint Type, params ulong[] Shape);

/// <summary>Closed schema binding helper. It does not guess an architecture from tensor names.</summary>
public sealed class ClosedDecisionProfile : ValidatedModelProfile
{
    private readonly Dictionary<string, int> _slots;
    private readonly string _name;
    private ClosedDecisionProfile(string name, GgufTensorInfo[] tensors, byte[]? tokenizer = null, int maximumTokens = 512)
        : base(tensors, 512 * 1024 * 1024, (ulong)CpuDecisionBuffers.EncoderBytesFor(maximumTokens) + 32 * 1024 * 1024UL)
    { _name = name; NativeTokenizer = tokenizer is null ? (ReadOnlyMemory<byte>?)null : new ReadOnlyMemory<byte>(tokenizer); _slots = tensors.Select((t, i) => (t.Name, Index: i)).ToDictionary(x => x.Name, x => x.Index, StringComparer.Ordinal); }
    public ReadOnlyMemory<byte>? NativeTokenizer { get; }
    public override string ProfileName => _name;
    public int Slot(string name) => _slots[name];
    public static ClosedDecisionProfile? ValidateNative(ModelValidationContext context, string profile, string configFile, string configSha,
        string tokenizerFile, string tokenizerSha, IReadOnlyList<DecisionTensorSpec> specs, IReadOnlyDictionary<string, uint> types,
        CancellationToken token, string sourceSha256, string? wattConfigSha = null, int maximumTokens = 512)
    {
        context.VerifyFileSha256(sourceSha256, token);
        static byte[] ReadChecked(ModelValidationContext context, string file, int limit, string expected, CancellationToken token)
        {
            byte[] data = context.ReadCompanionFile(file, limit, token).ToArray();
            if (Convert.ToHexStringLower(SHA256.HashData(data)) != expected) throw new EngineException(EngineError.UnsupportedProfile, "Fixed companion hash mismatch.", file);
            return data;
        }
        _ = ReadChecked(context, configFile, 65536, configSha, token);
        if (wattConfigSha is not null) _ = ReadChecked(context, "watt_config.json", 65536, wattConfigSha, token);
        byte[] tokenizer = ReadChecked(context, tokenizerFile, 40 * 1024 * 1024, tokenizerSha, token);
        var learned = specs.Where(x => !x.Name.StartsWith("maomi.", StringComparison.Ordinal)).ToArray();
        var directory = context.Document.Tensors.ToDictionary(x => x.Name, StringComparer.Ordinal);
        if (directory.Count != learned.Length) throw new EngineException(EngineError.UnsupportedProfile, "Fixed native tensor count mismatch.", "tensors");
        GgufTensorInfo[] bindings = new GgufTensorInfo[learned.Length];
        for (int i = 0; i < bindings.Length; i++)
        {
            token.ThrowIfCancellationRequested(); var spec = learned[i];
            if (!directory.TryGetValue(spec.Name, out var tensor) || !tensor.Dimensions.SequenceEqual(spec.Shape) || tensor.Type != types[spec.Name])
                throw new EngineException(EngineError.UnsupportedProfile, "Fixed native tensor shape/dtype mismatch.", spec.Name);
            bindings[i] = tensor;
        }
        return new(profile, bindings, tokenizer, maximumTokens);
    }
    public static ClosedDecisionProfile? Validate(ModelValidationContext context, string profileName, string sourceSha, string revision,
        string tokenizerSha, IReadOnlyList<DecisionTensorSpec> specs, CancellationToken token, int maximumTokens = 512)
    {
        var document = context.Document; var issues = context.Diagnostics; int before = issues.Count;
        string? Text(string key) => document.Metadata.TryGetValue(key, out var v) && v.Type == GgufValueType.String ? (string)v.Value : null;
        if (Text("maomi.profile") != profileName)
        { issues.Add(EngineError.UnsupportedProfile, "maomi.profile", null, "This module accepts only its frozen decision profile."); return null; }
        void Invalid(string key) => issues.Add(EngineError.InvalidModelSchema, key, null, "Frozen decision schema mismatch.");
        if (!document.Metadata.TryGetValue("maomi.schema_version", out var schema) || schema.Type != GgufValueType.UInt32 || (uint)schema.Value != 1) Invalid("maomi.schema_version");
        if (Text("maomi.source.sha256") != sourceSha || Text("maomi.source.revision") != revision) Invalid("maomi.source");
        if (Text("maomi.tokenizer.sha256") != tokenizerSha) Invalid("maomi.tokenizer.sha256");
        if (!BitConverter.IsLittleEndian || document.Tensors.Count != specs.Count || !document.HasCompleteTensorRanges) Invalid("tensors");
        HashSet<string> known = ["general.architecture", "general.name", "general.alignment", "maomi.profile", "maomi.schema_version", "maomi.source.sha256", "maomi.source.revision", "maomi.tokenizer.sha256"];
        foreach (string key in document.Metadata.Keys) if (!known.Contains(key)) Invalid(key);
        Dictionary<string, GgufTensorInfo> directory = document.Tensors.ToDictionary(x => x.Name, StringComparer.Ordinal);
        GgufTensorInfo[] bindings = new GgufTensorInfo[specs.Count];
        for (int i = 0; i < specs.Count; i++)
        {
            token.ThrowIfCancellationRequested(); var spec = specs[i];
            if (!directory.TryGetValue(spec.Name, out var tensor) || tensor.Type != spec.Type || !tensor.Dimensions.SequenceEqual(spec.Shape)) { Invalid(spec.Name); continue; }
            bindings[i] = tensor;
        }
        return issues.Count == before ? new(profileName, bindings, maximumTokens: maximumTokens) : null;
    }
}

/// <summary>Core-owned bounded constants; dense weights remain read-only mapped F32.</summary>
public sealed class DecisionModelConstants : LoadedModelConstants
{
    private DecisionTokenizer? _tokenizer;
    private float[][] _vectors;
    private float[] _cos, _sin;
    private DecisionModelConstants(DecisionTokenizer tokenizer, float[][] vectors, float[] cos, float[] sin)
    { _tokenizer = tokenizer; _vectors = vectors; _cos = cos; _sin = sin; }
    public int[] Encode(string text, bool special, int maxTokens, CancellationToken token)
        => (_tokenizer ?? throw new EngineException(EngineError.Disposed, "Constants disposed.", "constants")).Encode(text, special, maxTokens, token);
    public string DecodeUnigram(ReadOnlySpan<int> ids, CancellationToken token) => _tokenizer!.DecodeUnigram(ids, token);
    public ReadOnlySpan<float> Vector(int slot) => _vectors[slot];
    public ReadOnlySpan<float> Cos => _cos;
    public ReadOnlySpan<float> Sin => _sin;
    public static DecisionModelConstants Build(ClosedDecisionProfile profile, ModelLoadContext context, string tokenizerSha, bool rope, CancellationToken token)
    {
        DecisionTokenizer? tokenizer = null;
        if (profile.NativeTokenizer is { } native) tokenizer = new DecisionTokenizer(native.Span);
        else
        {
            int tokenizerSlot = profile.Slot("maomi.tokenizer");
            context.WithTensorBytes(tokenizerSlot, 0, checked((int)profile.Tensors[tokenizerSlot].ByteLength!.Value), static (bytes, state) =>
            {
                state.Token.ThrowIfCancellationRequested();
                if (Convert.ToHexStringLower(SHA256.HashData(bytes)) != state.Hash) throw new EngineException(EngineError.InvalidModelSchema, "Tokenizer payload hash mismatch.", "maomi.tokenizer");
                state.Result = new DecisionTokenizer(bytes);
            }, new TokenizerBuild(tokenizerSha, token, ref tokenizer));
        }
        try
        {
            float[][] vectors = new float[profile.Tensors.Count][];
            for (int i = 0; i < vectors.Length; i++)
            {
                token.ThrowIfCancellationRequested(); var tensor = profile.Tensors[i];
                if (tensor.Type is not (0 or 65536) || tensor.Dimensions.Count != 1) { vectors[i] = []; continue; }
                vectors[i] = new float[checked((int)tensor.Dimensions[0])];
                if (tensor.Type == 65536) context.WithTensorBytes(i, 0, checked(vectors[i].Length * 2), static (data, destination) => Maomi.LLM.Runtime.Kernels.Scalar.BFloat16Kernels.Decode(data, destination), vectors[i].AsSpan());
                else context.WithTensorBytes(i, 0, checked(vectors[i].Length * 4), static (data, destination) => MemoryMarshal.Cast<byte, float>(data).CopyTo(destination), vectors[i].AsSpan());
                CpuDecisionMath.Finite(vectors[i], token);
            }
            float[] cos = [], sin = [];
            if (rope)
            {
                cos = new float[8192 * 32]; sin = new float[cos.Length];
                for (int position = 0; position < 8192; position++)
                {
                    token.ThrowIfCancellationRequested();
                    for (int d = 0; d < 32; d++)
                    {
                        float angle = position * (1f / MathF.Pow(160000, (2 * d) / 64f));
                        (sin[position * 32 + d], cos[position * 32 + d]) = MathF.SinCos(angle);
                    }
                }
                if (profile.NativeTokenizer is null)
                {
                    context.WithTensorBytes(profile.Slot("maomi.rope.cos"), 0, 512 * 32 * 4, static (bytes, output) => MemoryMarshal.Cast<byte, float>(bytes).CopyTo(output), cos.AsSpan());
                    context.WithTensorBytes(profile.Slot("maomi.rope.sin"), 0, 512 * 32 * 4, static (bytes, output) => MemoryMarshal.Cast<byte, float>(bytes).CopyTo(output), sin.AsSpan());
                }
                CpuDecisionMath.Finite(cos, token); CpuDecisionMath.Finite(sin, token);
            }
            token.ThrowIfCancellationRequested(); return new(tokenizer!, vectors, cos, sin);
        }
        catch { tokenizer?.Dispose(); throw; }
    }
    public override void Dispose() { _tokenizer?.Dispose(); _tokenizer = null; _vectors = []; _cos = []; _sin = []; }
    internal ref struct TokenizerBuild(string hash, CancellationToken token, ref DecisionTokenizer? result)
    { internal string Hash = hash; internal CancellationToken Token = token; internal ref DecisionTokenizer? Result = ref result; }
}
