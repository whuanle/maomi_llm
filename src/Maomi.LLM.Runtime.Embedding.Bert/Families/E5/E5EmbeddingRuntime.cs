using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.Bert;

namespace Maomi.LLM.Runtime.Models.Embedding.E5;

public static class E5EmbeddingRuntime
{
    /// <summary>Loads one reusable text encoder. The returned encoder owns the model and its session.</summary>
    public static EmbeddingModel Load(string path, BertEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        var handle = ModelHandle<IEmbeddingSession>.Load(path, new() { MaxControlledBytes = 512L << 20 },
            new(Adapter), model => model.CreateE5EmbeddingSession(options), cancellationToken);
        return new(handle.Session, handle);
    }

    public static IReadOnlyList<BertEmbeddingDefinition> Definitions { get; } = Array.AsReadOnly(new BertEmbeddingDefinition[]
    {
        new("e5-small-v2", "e5", "intfloat/e5-small-v2", "ffb93f3bd4047442299a41ebb6fa998a38507c52", 384, 1536, 12, 12, 30522,
            "5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3", "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1", "F32", BertEmbeddingPooling.Mean, true, true)
    });
    private static readonly BertEmbeddingAdapter Instance = new("maomie5", Definitions.ToArray());
    public static ModelAdapter Adapter => Instance;

    /// <summary>Reserves FP32 panels. Set CpuKernels.AllowFp32Accumulation to enable AVX2/FMA acceleration.</summary>
    public static ModelAdapter PackedAdapter { get; } = new BertEmbeddingAdapter("maomie5", Definitions.ToArray()) { Packed = true };
    internal static ModelAdapter For(LoadedModel model) =>
        model?.Descriptor.ValidatedProfile is BertEmbeddingProfile { Packed: true } ? PackedAdapter : Adapter;

    /// <summary>Opt into shared FP32 projection panels.</summary>
    public static EmbeddingModel LoadPacked(string path, BertEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        var handle = ModelHandle<IEmbeddingSession>.Load(path, new()
        {
            MaxControlledBytes = 512L << 20,
            CpuKernels = new() { AllowFp32Accumulation = true }
        }, new(PackedAdapter), model => model.CreateE5EmbeddingSession(options), cancellationToken);
        return new(handle.Session, handle);
    }

    /// <summary>Compact 2..8 independent texts in order, without padding or cross-sentence attention.</summary>
    public static InferenceSession<BertBatch, IReadOnlyList<EmbeddingResult>> CreateE5BatchSession(
        this InferenceRuntime runtime, LoadedModel model, BertEmbeddingOptions? options = null,
        InferenceSessionOptions? sessionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (sessionOptions?.KvCacheLayout is not null)
            throw new ArgumentException("This embedding family has no cross-request KV.", nameof(sessionOptions));
        return runtime.CreateSession(model, For(model), new BertBatchProgram(new E5EmbeddingProgram(model, options)), sessionOptions);
    }

    public static InferenceSession<string, EmbeddingResult> CreateE5EmbeddingSession(this InferenceRuntime runtime, LoadedModel model,
        BertEmbeddingOptions? options = null, InferenceSessionOptions? sessionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (sessionOptions?.KvCacheLayout is not null) throw new ArgumentException("This embedding family has no cross-request KV.", nameof(sessionOptions));
        return runtime.CreateSession(model, For(model), new E5EmbeddingProgram(model, options), sessionOptions);
    }
    public static BertEmbeddingSession CreateE5EmbeddingSession(this LoadedModel model, BertEmbeddingOptions? options = null)
        => BertEmbeddingSession.Create(model, For(model), new E5EmbeddingProgram(model, options));
}

public sealed class E5EmbeddingProgram : BertEmbeddingProgram
{
    public E5EmbeddingProgram(LoadedModel model, BertEmbeddingOptions? options = null, IBertEmbeddingObserver? observer = null)
        : base(model, "e5", options, Prefix(model, options?.Role ?? EmbeddingTextRole.Raw), observer) { }
    private static string Prefix(LoadedModel model, EmbeddingTextRole role)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (!Enum.IsDefined(role)) throw new ArgumentOutOfRangeException(nameof(role));
        return role == EmbeddingTextRole.Query ? "query: " : role == EmbeddingTextRole.Passage ? "passage: " : "";
    }
}
