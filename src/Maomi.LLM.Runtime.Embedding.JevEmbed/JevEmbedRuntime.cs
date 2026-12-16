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
    public static ModelAdapter Qwen2Adapter => Qwen2;
    public static ModelAdapter Qwen3Adapter => Qwen3;
    public static IReadOnlyList<ModelAdapter> Adapters { get; } = Array.AsReadOnly<ModelAdapter>([Qwen2, Qwen3]);

    /// <summary>No prompt is added. Input follows stripped SentenceTransformer-compatible single-string preprocessing.</summary>
    public static JevEmbedSession CreateJevEmbedSession(this LoadedModel model, EmbeddingSessionOptions? options = null) => JevEmbedSession.Create(model, options);
}

internal sealed class JevEmbedAdapter(JevEmbedSpec spec) : ModelAdapter<JevEmbedProfile, JevEmbedConstants>(spec.Architecture, 1024 * 1024, 512)
{
    public override string SafetensorsModelType => spec.IsQwen3 ? "qwen3" : "qwen2";
    protected override JevEmbedProfile? Validate(ModelValidationContext context, CancellationToken ct) => JevEmbedProfile.Validate(context, spec, ct);
    protected override JevEmbedConstants BuildConstants(JevEmbedProfile profile, ModelLoadContext context, CancellationToken ct) => new(profile, context, ct);
}
