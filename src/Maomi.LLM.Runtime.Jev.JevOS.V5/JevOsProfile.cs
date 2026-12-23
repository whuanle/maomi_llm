using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal sealed class JevOsProfile(GgufTensorInfo[] tensors, string[] tokens, string[] merges, int[] types, JevOsAdapter adapter)
    : ValidatedModelProfile(tensors, 96 * 1024 * 1024 + JevOsConstants.HeaderFloats * sizeof(float) + 128
        + (adapter.Mode == ProjectionMode.PackedInt8 ? JevOsPackedWeights.Reservation : 0UL), JevOsBuffers.Bytes + 16 * 1024 * 1024UL)
{
    internal JevOsAdapter Adapter { get; } = adapter;
    internal readonly string[] Tokens = tokens, Merges = merges;
    internal readonly int[] Types = types;
    internal const int Hidden = 1536, FeedForward = 4608, Layers = 17, Heads = 16, KvHeads = 2, HeadWidth = 128, Vocab = 130560;
    internal const float RmsEpsilon = 1e-6f;
    internal const double RopeBase = 5000000;
    internal int RowBytes(int slot) => checked((int)(Tensors[slot].ByteLength!.Value / Tensors[slot].Dimensions[1]));
    internal static JevOsProfile? Validate(ModelValidationContext context, CancellationToken ct, JevOsAdapter adapter)
    {
        var doc = context.Document; var issues = context.Diagnostics; int before = issues.Count;
        string? Text(string key) => doc.Metadata.TryGetValue(key, out var v) && v.Type == GgufValueType.String ? (string)v.Value : null;
        bool Number(string key, uint expected) => doc.Metadata.TryGetValue(key, out var v) && v.Type == GgufValueType.UInt32 && (uint)v.Value == expected;
        bool Real(string key, float expected) => doc.Metadata.TryGetValue(key, out var v) && v.Type == GgufValueType.Float32 && (float)v.Value == expected;
        const string version = JevOsRuntime.ModelVersion;
        void Invalid(string key) => issues.Add(EngineError.InvalidModelSchema, key, null, $"Expected the frozen JevOS {version} binary tensor profile.");
        if (Text("general.basename") != "jevos" || Text("general.version") != version || Text("jev.prompt_version") != "binary")
        { issues.Add(EngineError.UnsupportedProfile, "jev.prompt_version", null, $"Only JevOS {version} binary decisions are implemented by this package."); return null; }
        if (!Number("general.file_type", 7))
        {
            issues.Add(EngineError.UnsupportedProfile, "general.file_type", null,
                "This package requires JevOS v5 Q8_0.");
            return null;
        }
        if (adapter.Mode != ProjectionMode.Float && !JevOsInt8Projection.Supported(context.Kernels))
        {
            issues.Add(EngineError.UnsupportedInstructionSet, "cpu", null,
                "JevOS Q8 with INT8 activations requires .NET 10+, AVX2, FMA and AVX-VNNI.");
            return null;
        }
        foreach (var (key, expected) in new (string, uint)[]
        {
            ("llama.block_count", Layers), ("llama.embedding_length", Hidden), ("llama.feed_forward_length", FeedForward),
            ("llama.attention.head_count", Heads), ("llama.attention.head_count_kv", KvHeads),
            ("llama.attention.key_length", HeadWidth), ("llama.attention.value_length", HeadWidth),
            ("llama.vocab_size", Vocab), ("llama.rope.dimension_count", HeadWidth), ("llama.context_length", 131072),
            ("general.quantization_version", 2), ("tokenizer.ggml.bos_token_id", 0),
            ("tokenizer.ggml.eos_token_id", 1), ("tokenizer.ggml.unknown_token_id", 130074), ("tokenizer.ggml.padding_token_id", 1)
        }) if (!Number(key, expected)) Invalid(key);
        if (!Real("llama.rope.freq_base", (float)RopeBase)) Invalid("llama.rope.freq_base");
        if (!Real("llama.attention.layer_norm_rms_epsilon", RmsEpsilon)) Invalid("llama.attention.layer_norm_rms_epsilon");
        if (Text("tokenizer.ggml.model") != "gpt2" || Text("tokenizer.ggml.pre") != "minicpm5") Invalid("tokenizer.ggml.pre");
        if (!BitConverter.IsLittleEndian) Invalid("endianness");
        HashSet<string> knownLlamaKeys = ["llama.block_count", "llama.context_length", "llama.embedding_length", "llama.feed_forward_length",
            "llama.attention.head_count", "llama.attention.head_count_kv", "llama.attention.key_length", "llama.attention.value_length",
            "llama.attention.layer_norm_rms_epsilon", "llama.rope.freq_base", "llama.rope.dimension_count", "llama.vocab_size"];
        foreach (string key in doc.Metadata.Keys)
            if (key.StartsWith("llama.", StringComparison.Ordinal) && !knownLlamaKeys.Contains(key)) Invalid(key);
        foreach (var (key, expected) in new[] { ("tokenizer.ggml.add_bos_token", true), ("tokenizer.ggml.add_sep_token", false) })
            if (!doc.Metadata.TryGetValue(key, out var value) || value.Type != GgufValueType.Bool || (bool)value.Value != expected) Invalid(key);
        var specs = Specs();
        GgufTensorInfo[] bindings = new GgufTensorInfo[specs.Count];
        if (doc.Tensors.Count != specs.Count || !doc.HasCompleteTensorRanges) Invalid("tensors");
        for (int i = 0; i < specs.Count; i++)
        {
            ct.ThrowIfCancellationRequested(); var spec = specs[i];
            var tensor = doc.Tensors.FirstOrDefault(t => t.Name == spec.Name);
            if (tensor is null || tensor.Type != spec.Type || !tensor.Dimensions.SequenceEqual(spec.Shape)) { Invalid(spec.Name); continue; }
            bindings[i] = tensor;
        }
        string[]? tokens = Strings(doc, "tokenizer.ggml.tokens", Vocab, "89968536fc5c846dad2c596fcbbcdbcbe66c186327b37aa7e98e6c26d5a8c1eb", ct);
        string[]? merges = Strings(doc, "tokenizer.ggml.merges", 129794, "6cc598318504a0bb5d89a71b9e15b50a7f29622e1b88ddedcfb8b4fdc6bf3a03", ct);
        int[]? types = TypesArray(doc, ct);
        if (tokens is null) Invalid("tokenizer.ggml.tokens");
        if (merges is null) Invalid("tokenizer.ggml.merges");
        if (types is null) Invalid("tokenizer.ggml.token_type");
        ct.ThrowIfCancellationRequested();
        return issues.Count == before ? new(bindings, tokens!, merges!, types!, adapter) : null;
    }
    private sealed record Spec(string Name, uint Type, ulong[] Shape);
    private static List<Spec> Specs()
    {
        const uint dense = 8;
        List<Spec> s = [new("token_embd.weight", dense, [Hidden, Vocab]), new("output_norm.weight", 0, [Hidden]), new("output.weight", 8, [Hidden, Vocab])];
        for (int l = 0; l < Layers; l++)
        {
            string p = $"blk.{l}.";
            s.AddRange([new(p + "attn_norm.weight", 0, [Hidden]), new(p + "attn_q.weight", dense, [Hidden, Heads * HeadWidth]),
                new(p + "attn_k.weight", dense, [Hidden, KvHeads * HeadWidth]), new(p + "attn_v.weight", dense, [Hidden, KvHeads * HeadWidth]),
                new(p + "attn_output.weight", dense, [Heads * HeadWidth, Hidden]), new(p + "ffn_norm.weight", 0, [Hidden]),
                new(p + "ffn_gate.weight", dense, [Hidden, FeedForward]), new(p + "ffn_up.weight", dense, [Hidden, FeedForward]),
                new(p + "ffn_down.weight", dense, [FeedForward, Hidden])]);
        }
        return s;
    }
    private static string[]? Strings(GgufDocument doc, string key, int count, string digest, CancellationToken ct)
    {
        if (!doc.Metadata.TryGetValue(key, out var field) || field.Type != GgufValueType.Array || field.ElementType != GgufValueType.String || field.Items.Count != count) return null;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        string[] values = new string[count]; Span<byte> buffer = stackalloc byte[4096];
        for (int i = 0; i < count; i++)
        {
            ct.ThrowIfCancellationRequested(); string text = (string)field.Items[i].Value;
            int n = Encoding.UTF8.GetByteCount(text); if (n > buffer.Length - 4) return null;
            BinaryPrimitives.WriteInt32LittleEndian(buffer, n); Encoding.UTF8.GetBytes(text, buffer[4..]); hash.AppendData(buffer[..(n + 4)]); values[i] = text;
        }
        return Convert.ToHexStringLower(hash.GetHashAndReset()) == digest ? values : null;
    }
    private static int[]? TypesArray(GgufDocument doc, CancellationToken ct)
    {
        if (!doc.Metadata.TryGetValue("tokenizer.ggml.token_type", out var field) || field.Type != GgufValueType.Array || field.ElementType != GgufValueType.Int32 || field.Items.Count != Vocab) return null;
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256); int[] types = new int[Vocab]; Span<byte> b = stackalloc byte[4];
        for (int i = 0; i < types.Length; i++) { ct.ThrowIfCancellationRequested(); types[i] = (int)field.Items[i].Value; BinaryPrimitives.WriteInt32LittleEndian(b, types[i]); hash.AppendData(b); }
        return Convert.ToHexStringLower(hash.GetHashAndReset()) == "22e1186fdb7ce7868130cc7d1044cdee606f08921e04f69c248ee3336c3e73a4" ? types : null;
    }
}
