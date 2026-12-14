using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Inference;
using Maomi.Runtime.Models.Embedding.Encoders;

namespace Maomi.Runtime.Models.Embedding.MultilingualMiniLM;

public static class MultilingualMiniLMEmbeddingRuntime
{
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
