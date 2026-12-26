using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
namespace Maomi.LLM.Runtime.Models.Embedding.MiniLM;
public static class MiniLmEmbeddingRuntime
{
    /// <summary>Loads one reusable text encoder. The returned encoder owns the model and its session.</summary>
    public static EmbeddingModel Load(string path, EmbeddingSessionOptions? options = null, CancellationToken cancellationToken = default)
    {
        var handle = ModelHandle<IEmbeddingSession>.Load(path, new() { MaxControlledBytes = 512L << 20 },
            new(Adapter), model => model.CreateMiniLmEmbeddingSession(options), cancellationToken);
        return new(handle.Session, handle);
    }

    internal static readonly BertAdapter Instance=new();
    public static ModelAdapter Adapter => Instance;

    /// <summary>Reserves FP32 panels. Set CpuKernels.AllowFp32Accumulation to enable AVX2/FMA acceleration.</summary>
    public static ModelAdapter PackedAdapter { get; } = new BertAdapter(true);
    internal static ModelAdapter For(LoadedModel model) =>
        model?.Descriptor.ValidatedProfile is BertProfile { Packed: true } ? PackedAdapter : Adapter;

    /// <summary>Opt into shared FP32 projection panels.</summary>
    public static EmbeddingModel LoadPacked(string path, EmbeddingSessionOptions? options = null, CancellationToken cancellationToken = default)
    {
        var handle = ModelHandle<IEmbeddingSession>.Load(path, new()
        {
            MaxControlledBytes = 512L << 20,
            CpuKernels = new() { AllowFp32Accumulation = true }
        }, new(PackedAdapter), model => model.CreateMiniLmEmbeddingSession(options), cancellationToken);
        return new(handle.Session, handle);
    }

    public static MiniLmEmbeddingSession CreateMiniLmEmbeddingSession(this LoadedModel model,EmbeddingSessionOptions? options=null) => MiniLmEmbeddingSession.Create(model,options);
    /// <summary>Batch projection for 2..8 independent sentences on a caller-owned runtime.</summary>
    public static InferenceSession<MiniLmBatch, IReadOnlyList<EmbeddingResult>> CreateMiniLmBatchSession(
        this InferenceRuntime runtime, LoadedModel model, EmbeddingSessionOptions? options = null,
        InferenceSessionOptions? sessionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (sessionOptions?.KvCacheLayout is not null)
            throw new ArgumentException("MiniLM has no cross-request KV cache.", nameof(sessionOptions));
        return runtime.CreateSession(model, For(model), new MiniLmBatchProgram(model, options), sessionOptions);
    }
    /// <summary>Creates a production Core session on a host-owned runtime. No persistent KV is used.</summary>
    public static InferenceSession<string, EmbeddingResult> CreateMiniLmEmbeddingSession(this InferenceRuntime runtime,
        LoadedModel model, EmbeddingSessionOptions? options = null, InferenceSessionOptions? sessionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (sessionOptions?.KvCacheLayout is not null)
            throw new ArgumentException("MiniLM has no cross-request KV cache.", nameof(sessionOptions));
        return runtime.CreateSession(model, For(model), new MiniLmEmbeddingProgram(model, options), sessionOptions);
    }
}
internal sealed class BertAdapter(bool packed = false) : ModelAdapter<BertProfile,BertConstants>("maomibert",12*1024*1024,512)
{
    public override string? SafetensorsModelType => "bert";
    // GGUF JSON/schema validation plus bounded native source assets, vocabulary construction and diagnostics.
    protected override BertProfile? Validate(ModelValidationContext context,CancellationToken ct) =>
        context.Document.FileFormat == ModelFileFormat.Safetensors ? BertSafetensorsProfile.Validate(context,ct,packed) :
        BertProfile.Validate(context.Document,context.Diagnostics,ct,packed);
    protected override BertConstants BuildConstants(BertProfile profile,ModelLoadContext context,CancellationToken ct) => profile.BuildConstants(ct);
}
