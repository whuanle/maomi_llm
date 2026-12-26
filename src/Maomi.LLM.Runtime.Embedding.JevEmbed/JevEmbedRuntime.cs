using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

/// <summary>Explicit host registration for the two F32 JevEmbed profiles (original Safetensors and derived GGUF).</summary>
public static class JevEmbedRuntime
{
    /// <summary>Loads one reusable text encoder. The returned encoder owns the model and its session.</summary>
    public static EmbeddingModel Load(string path, EmbeddingSessionOptions? options = null, CancellationToken cancellationToken = default)
    {
        var handle = ModelHandle<IEmbeddingSession>.Load(path, new() { MaxControlledBytes = 4L << 30 },
            new(Qwen2, Qwen3), model => model.CreateJevEmbedSession(options), cancellationToken);
        return new(handle.Session, handle);
    }

    internal static readonly JevEmbedAdapter Qwen2 = new(JevEmbedSpec.Qwen2);
    internal static readonly JevEmbedAdapter Qwen3 = new(JevEmbedSpec.Qwen3);
    internal static readonly JevEmbedAdapter Qwen2Int8 = new(JevEmbedSpec.Qwen2, int8: true);
    internal static readonly JevEmbedAdapter Qwen3Int8 = new(JevEmbedSpec.Qwen3, int8: true);
    public static ModelAdapter Qwen2Adapter => Qwen2;
    public static ModelAdapter Qwen3Adapter => Qwen3;
    /// <summary>Opt-in KaLM FFN quantization for 128+ tokens. Requires .NET 10+, AVX-VNNI, AVX2, FMA and FP32 accumulation. Use a separate index.</summary>
    public static ModelAdapter Qwen2Int8Adapter => Qwen2Int8;
    /// <summary>Opt-in Qwen3 FFN quantization for 128+ tokens except the final layer. Same requirements as Qwen2Int8Adapter.</summary>
    public static ModelAdapter Qwen3Int8Adapter => Qwen3Int8;
    /// <summary>Use a verified, read-only mapped KaLM INT8 file instead of packing on first use.</summary>
    public static ModelAdapter CreateQwen2Int8Adapter(string path) =>
        new JevEmbedAdapter(JevEmbedSpec.Qwen2, int8: true, packedPath: Path.GetFullPath(path));

    /// <summary>Use a verified, read-only mapped Qwen3 INT8 file instead of packing on first use.</summary>
    public static ModelAdapter CreateQwen3Int8Adapter(string path) =>
        new JevEmbedAdapter(JevEmbedSpec.Qwen3, int8: true, packedPath: Path.GetFullPath(path));

    /// <summary>Export a packed file from an ordinary INT8 model using one session allowance. Never overwrites an existing file.</summary>
    public static void ExportInt8Weights(LoadedModel model, string path, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        cancellationToken.ThrowIfCancellationRequested();
        if (model.Descriptor.ValidatedProfile is not JevEmbedProfile { Int8: true, Adapter.PackedPath: null } profile)
            throw new EngineException(EngineError.UnsupportedProfile, "Export requires a non-mapped JevEmbed INT8 adapter.", "maomi.profile");
        string target = Path.GetFullPath(path);
        if (File.Exists(target)) throw new IOException("The INT8 weight file already exists.");
        using var lease = model.AcquireSessionLease(profile.Adapter);
        model.CpuScheduler.Execute(ct => JevInt8File.Export(lease, target, ct), cancellationToken);
    }

    public static IReadOnlyList<ModelAdapter> Adapters { get; } = Array.AsReadOnly<ModelAdapter>([Qwen2, Qwen3]);

    /// <summary>No prompt is added. Input follows stripped SentenceTransformer-compatible single-string preprocessing.</summary>
    public static JevEmbedSession CreateJevEmbedSession(this LoadedModel model, EmbeddingSessionOptions? options = null) => JevEmbedSession.Create(model, options);
}

internal sealed class JevEmbedAdapter(JevEmbedSpec spec, bool int8 = false, string? packedPath = null) : ModelAdapter<JevEmbedProfile, JevEmbedConstants>(spec.Architecture, 1024 * 1024, 512)
{
    internal string? PackedPath { get; } = packedPath;
    public override string SafetensorsModelType => spec.IsQwen3 ? "qwen3" : "qwen2";
    protected override JevEmbedProfile? Validate(ModelValidationContext context, CancellationToken ct) => JevEmbedProfile.Validate(context, spec, ct, int8, this);
    protected override JevEmbedConstants BuildConstants(JevEmbedProfile profile, ModelLoadContext context, CancellationToken ct) => new(profile, context, ct);
}
