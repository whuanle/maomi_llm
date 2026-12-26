using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.Bert;

namespace Maomi.LLM.Runtime.Models.Embedding.Bge;

public static class BgeEmbeddingRuntime
{
    /// <summary>Loads one reusable text encoder. The returned encoder owns the model and its session.</summary>
    public static EmbeddingModel Load(string path, BertEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        var handle = ModelHandle<IEmbeddingSession>.Load(path, new() { MaxControlledBytes = 512L << 20 },
            new(Adapter), model => model.CreateBgeEmbeddingSession(options), cancellationToken);
        return new(handle.Session, handle);
    }

    public static IReadOnlyList<BertEmbeddingDefinition> Definitions { get; } = Array.AsReadOnly(new BertEmbeddingDefinition[]
    {
        new("bge-small-en-v1.5", "bge", "BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a", 384, 1536, 12, 12, 30522,
            "094f8e891b932f2000c92cfc663bac4c62069f5d8af5b5278c4306aef3084750", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3", "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad", "F32", BertEmbeddingPooling.Cls, true, true),
        new("bge-small-zh-v1.5", "bge", "BAAI/bge-small-zh-v1.5", "7999e1d3359715c523056ef9478215996d62a620", 512, 2048, 4, 8, 21128,
            "3853a7979202c348751b753e36f579c41d8da7d36af617d3d907e1fc9b441f2a", "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26", "45bbac6b341c319adc98a532532882e91a9cefc0329aa57bac9ae761c27b291c", "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026", "F32", BertEmbeddingPooling.Cls, false, false)
    });
    private static readonly BertEmbeddingAdapter Instance = new("maomibge", Definitions.ToArray());
    public static ModelAdapter Adapter => Instance;

    /// <summary>Reserves FP32 panels. Set CpuKernels.AllowFp32Accumulation to enable AVX2/FMA acceleration.</summary>
    public static ModelAdapter PackedAdapter { get; } = new BertEmbeddingAdapter("maomibge", Definitions.ToArray()) { Packed = true };
    internal static ModelAdapter For(LoadedModel model) =>
        model?.Descriptor.ValidatedProfile is BertEmbeddingProfile { Packed: true } ? PackedAdapter : Adapter;

    /// <summary>Opt into shared FP32 projection panels.</summary>
    public static EmbeddingModel LoadPacked(string path, BertEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        var handle = ModelHandle<IEmbeddingSession>.Load(path, new()
        {
            MaxControlledBytes = 512L << 20,
            CpuKernels = new() { AllowFp32Accumulation = true }
        }, new(PackedAdapter), model => model.CreateBgeEmbeddingSession(options), cancellationToken);
        return new(handle.Session, handle);
    }

    /// <summary>Compact 2..8 independent texts in order, without padding or cross-sentence attention.</summary>
    public static InferenceSession<BertBatch, IReadOnlyList<EmbeddingResult>> CreateBgeBatchSession(
        this InferenceRuntime runtime, LoadedModel model, BertEmbeddingOptions? options = null,
        InferenceSessionOptions? sessionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (sessionOptions?.KvCacheLayout is not null)
            throw new ArgumentException("This embedding family has no cross-request KV.", nameof(sessionOptions));
        return runtime.CreateSession(model, For(model), new BertBatchProgram(new BgeEmbeddingProgram(model, options)), sessionOptions);
    }

    public static InferenceSession<string, EmbeddingResult> CreateBgeEmbeddingSession(this InferenceRuntime runtime, LoadedModel model,
        BertEmbeddingOptions? options = null, InferenceSessionOptions? sessionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (sessionOptions?.KvCacheLayout is not null) throw new ArgumentException("This embedding family has no cross-request KV.", nameof(sessionOptions));
        return runtime.CreateSession(model, For(model), new BgeEmbeddingProgram(model, options), sessionOptions);
    }
    public static BertEmbeddingSession CreateBgeEmbeddingSession(this LoadedModel model, BertEmbeddingOptions? options = null)
        => BertEmbeddingSession.Create(model, For(model), new BgeEmbeddingProgram(model, options));
}

public sealed class BgeEmbeddingProgram : BertEmbeddingProgram
{
    public BgeEmbeddingProgram(LoadedModel model, BertEmbeddingOptions? options = null, IBertEmbeddingObserver? observer = null)
        : base(model, "bge", options, Prefix(model, options?.Role ?? EmbeddingTextRole.Raw), observer) { }
    private static string Prefix(LoadedModel model, EmbeddingTextRole role)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (!Enum.IsDefined(role)) throw new ArgumentOutOfRangeException(nameof(role));
        if (role != EmbeddingTextRole.Query) return "";
        return QueryPrefix((model.Descriptor.ValidatedProfile as BertEmbeddingProfile)?.Definition.Id);
    }
    internal static string QueryPrefix(string? id) => id == "bge-small-zh-v1.5"
            ? "为这个句子生成表示以用于检索相关文章：" : "Represent this sentence for searching relevant passages: ";
}
