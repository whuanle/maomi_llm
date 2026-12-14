using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Inference;
using Maomi.Runtime.Models.Embedding.Bert;

namespace Maomi.Runtime.Models.Embedding.E5;

public static class E5EmbeddingRuntime
{
    public static IReadOnlyList<BertEmbeddingDefinition> Definitions { get; } = Array.AsReadOnly(new BertEmbeddingDefinition[]
    {
        new("e5-small-v2", "e5", "intfloat/e5-small-v2", "ffb93f3bd4047442299a41ebb6fa998a38507c52", 384, 1536, 12, 12, 30522,
            "5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66", "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3", "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1", "F32", BertEmbeddingPooling.Mean, true, true)
    });
    private static readonly BertEmbeddingAdapter Instance = new("maomie5", Definitions.ToArray());
    public static ModelAdapter Adapter => Instance;
    public static InferenceSession<string, EmbeddingResult> CreateE5EmbeddingSession(this InferenceRuntime runtime, LoadedModel model,
        BertEmbeddingOptions? options = null, InferenceSessionOptions? sessionOptions = null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if (sessionOptions?.KvCacheLayout is not null) throw new ArgumentException("This embedding family has no cross-request KV.", nameof(sessionOptions));
        return runtime.CreateSession(model, Adapter, new E5EmbeddingProgram(model, options), sessionOptions);
    }
    public static BertEmbeddingSession CreateE5EmbeddingSession(this LoadedModel model, BertEmbeddingOptions? options = null)
        => BertEmbeddingSession.Create(model, Adapter, new E5EmbeddingProgram(model, options));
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
