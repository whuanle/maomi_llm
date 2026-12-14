using Maomi.Runtime.Models.Embedding;
using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Inference;
namespace Maomi.Runtime.Models.Embedding.MiniLM;
public static class MiniLmEmbeddingRuntime
{
    internal static readonly BertAdapter Instance=new();
    public static ModelAdapter Adapter => Instance;
    public static MiniLmEmbeddingSession CreateMiniLmEmbeddingSession(this LoadedModel model,EmbeddingSessionOptions? options=null) => MiniLmEmbeddingSession.Create(model,options);
    /// <summary>Batch projection for 2..8 independent sentences on a caller-owned runtime.</summary>
    public static InferenceSession<MiniLmBatch, IReadOnlyList<EmbeddingResult>> CreateMiniLmBatchSession(
        this InferenceRuntime runtime, LoadedModel model, EmbeddingSessionOptions? options = null,
        InferenceSessionOptions? sessionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (sessionOptions?.KvCacheLayout is not null)
            throw new ArgumentException("MiniLM has no cross-request KV cache.", nameof(sessionOptions));
        return runtime.CreateSession(model, Adapter, new MiniLmBatchProgram(model, options), sessionOptions);
    }
    /// <summary>Creates a production Core session on a host-owned runtime. No persistent KV is used.</summary>
    public static InferenceSession<string, EmbeddingResult> CreateMiniLmEmbeddingSession(this InferenceRuntime runtime,
        LoadedModel model, EmbeddingSessionOptions? options = null, InferenceSessionOptions? sessionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (sessionOptions?.KvCacheLayout is not null)
            throw new ArgumentException("MiniLM has no cross-request KV cache.", nameof(sessionOptions));
        return runtime.CreateSession(model, Adapter, new MiniLmEmbeddingProgram(model, options), sessionOptions);
    }
}
internal sealed class BertAdapter() : ModelAdapter<BertProfile,BertConstants>("maomibert",12*1024*1024,512)
{
    public override string? SafetensorsModelType => "bert";
    // GGUF JSON/schema validation plus bounded native source assets, vocabulary construction and diagnostics.
    protected override BertProfile? Validate(ModelValidationContext context,CancellationToken ct) =>
        context.Document.FileFormat == ModelFileFormat.Safetensors ? BertSafetensorsProfile.Validate(context,ct) :
        BertProfile.Validate(context.Document,context.Diagnostics,ct);
    protected override BertConstants BuildConstants(BertProfile profile,ModelLoadContext context,CancellationToken ct) => profile.BuildConstants(ct);
}
