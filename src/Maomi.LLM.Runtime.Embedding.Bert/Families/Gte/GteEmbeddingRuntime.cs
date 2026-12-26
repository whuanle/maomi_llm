using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.Bert;

namespace Maomi.LLM.Runtime.Models.Embedding.Gte;

public static class GteEmbeddingRuntime
{
    /// <summary>Loads one reusable text encoder. The returned encoder owns the model and its session.</summary>
    public static EmbeddingModel Load(string path, BertEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        var handle = ModelHandle<IEmbeddingSession>.Load(path, new() { MaxControlledBytes = 512L << 20 },
            new(Adapter), model => model.CreateGteEmbeddingSession(options), cancellationToken);
        return new(handle.Session, handle);
    }

    public static IReadOnlyList<BertEmbeddingDefinition> Definitions { get; } = Array.AsReadOnly(new BertEmbeddingDefinition[]
    {
        new("gte-small", "gte", "thenlper/gte-small", "17e1f347d17fe144873b1201da91788898c639cd", 384, 1536, 12, 12, 30522,
            "00273cdfb3e05c7304d180270bdef8adae45023e7bdfc396338bdd815943dc59", "da0e79933b9ed51798a3ae27893d3c5fa4a201126cef75586296df9b4d2c62a0", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3", "9a1eb90bbac323ea08aa5629b624fe6ae75db121b904799c2266a1e2c2de22d2", "F16", BertEmbeddingPooling.Mean, true, true)
    });
    private static readonly BertEmbeddingAdapter Instance = new("maomigte", Definitions.ToArray());
    public static ModelAdapter Adapter => Instance;

    /// <summary>Reserves FP32 panels. Set CpuKernels.AllowFp32Accumulation to enable AVX2/FMA acceleration.</summary>
    public static ModelAdapter PackedAdapter { get; } = new BertEmbeddingAdapter("maomigte", Definitions.ToArray()) { Packed = true };
    internal static ModelAdapter For(LoadedModel model) =>
        model?.Descriptor.ValidatedProfile is BertEmbeddingProfile { Packed: true } ? PackedAdapter : Adapter;

    /// <summary>Opt into shared FP32 projection panels.</summary>
    public static EmbeddingModel LoadPacked(string path, BertEmbeddingOptions? options = null, CancellationToken cancellationToken = default)
    {
        var handle = ModelHandle<IEmbeddingSession>.Load(path, new()
        {
            MaxControlledBytes = 512L << 20,
            CpuKernels = new() { AllowFp32Accumulation = true }
        }, new(PackedAdapter), model => model.CreateGteEmbeddingSession(options), cancellationToken);
        return new(handle.Session, handle);
    }

    /// <summary>Compact 2..8 independent texts in order, without padding or cross-sentence attention.</summary>
    public static InferenceSession<BertBatch, IReadOnlyList<EmbeddingResult>> CreateGteBatchSession(
        this InferenceRuntime runtime, LoadedModel model, BertEmbeddingOptions? options = null,
        InferenceSessionOptions? sessionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (sessionOptions?.KvCacheLayout is not null)
            throw new ArgumentException("This embedding family has no cross-request KV.", nameof(sessionOptions));
        return runtime.CreateSession(model, For(model), new BertBatchProgram(new GteEmbeddingProgram(model, options)), sessionOptions);
    }

    public static InferenceSession<string, EmbeddingResult> CreateGteEmbeddingSession(this InferenceRuntime runtime, LoadedModel model,
        BertEmbeddingOptions? options = null, InferenceSessionOptions? sessionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (sessionOptions?.KvCacheLayout is not null) throw new ArgumentException("This embedding family has no cross-request KV.", nameof(sessionOptions));
        return runtime.CreateSession(model, For(model), new GteEmbeddingProgram(model, options), sessionOptions);
    }
    public static BertEmbeddingSession CreateGteEmbeddingSession(this LoadedModel model, BertEmbeddingOptions? options = null)
        => BertEmbeddingSession.Create(model, For(model), new GteEmbeddingProgram(model, options));
}

public sealed class GteEmbeddingProgram : BertEmbeddingProgram
{
    public GteEmbeddingProgram(LoadedModel model, BertEmbeddingOptions? options = null, IBertEmbeddingObserver? observer = null)
        : base(model, "gte", options, Prefix(model, options?.Role ?? EmbeddingTextRole.Raw), observer) { }
    private static string Prefix(LoadedModel model, EmbeddingTextRole role)
    {
        ArgumentNullException.ThrowIfNull(model);
        if (!Enum.IsDefined(role)) throw new ArgumentOutOfRangeException(nameof(role));
        return ""; // GTE-small uses symmetric, unprefixed text for all roles.
    }
}
