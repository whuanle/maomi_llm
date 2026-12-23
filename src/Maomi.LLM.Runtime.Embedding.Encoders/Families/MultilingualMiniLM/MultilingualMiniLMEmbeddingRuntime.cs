using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;

namespace Maomi.LLM.Runtime.Models.Embedding.MultilingualMiniLM;

public static class MultilingualMiniLMEmbeddingRuntime
{
    /// <summary>Loads one reusable text encoder. The returned encoder owns the model and its session.</summary>
    public static EmbeddingModel Load(string path, EncoderOptions? options = null, CancellationToken cancellationToken = default)
    {
        var handle = ModelHandle<IEmbeddingSession>.Load(path, new() { MaxControlledBytes = 2L << 30 },
            new(Adapter), model => model.CreateMultilingualMiniLMEmbeddingSession(options), cancellationToken);
        return new(handle.Session, handle);
    }

    private static readonly EncoderAdapter Instance=new("multilingualminilm");
    public static ModelAdapter Adapter=>Instance;
    public static EncoderDefinition Definition=>Instance.Definition;
    public static InferenceSession<string,EmbeddingResult> CreateMultilingualMiniLMEmbeddingSession(this InferenceRuntime runtime,LoadedModel model,
        EncoderOptions? options=null,InferenceSessionOptions? sessionOptions=null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if(sessionOptions?.KvCacheLayout is not null)throw new ArgumentException("Encoder has no cross-request KV.",nameof(sessionOptions));
        return runtime.CreateSession(model,Adapter,new MultilingualMiniLMEmbeddingProgram(model,options),sessionOptions);
    }
    public static EncoderSession CreateMultilingualMiniLMEmbeddingSession(this LoadedModel model,EncoderOptions? options=null)
        =>EncoderSession.Create(model,Adapter,new MultilingualMiniLMEmbeddingProgram(model,options));
}

public sealed class MultilingualMiniLMEmbeddingProgram : EncoderProgram
{
    public MultilingualMiniLMEmbeddingProgram(LoadedModel model,EncoderOptions? options=null,IEncoderObserver? observer=null)
        :base(model,"multilingualminilm",options,observer) { }
}
