using Maomi.Runtime.Extensibility;

namespace Maomi.Runtime.Models.Embedding.JevEmbed;

/// <summary>Explicit host registration for the two derived GGUF F32 JevEmbed profiles.</summary>
public static class JevEmbedRuntime
{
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
    protected override JevEmbedProfile? Validate(ModelValidationContext context, CancellationToken ct) => JevEmbedProfile.Validate(context, spec, ct);
    protected override JevEmbedConstants BuildConstants(JevEmbedProfile profile, ModelLoadContext context, CancellationToken ct) => new(profile, context, ct);
}
