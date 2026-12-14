using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Inference;
using Maomi.Runtime.Models.Embedding.Encoders;

namespace Maomi.Runtime.Models.Embedding.Granite;

public static class GraniteEmbeddingRuntime
{
    private static readonly EncoderAdapter Instance=new("granite");
    public static ModelAdapter Adapter=>Instance;
    public static EncoderDefinition Definition=>Instance.Definition;
    public static InferenceSession<string,EmbeddingResult> CreateGraniteEmbeddingSession(this InferenceRuntime runtime,LoadedModel model,
        EncoderOptions? options=null,InferenceSessionOptions? sessionOptions=null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if(sessionOptions?.KvCacheLayout is not null)throw new ArgumentException("Encoder has no cross-request KV.",nameof(sessionOptions));
        return runtime.CreateSession(model,Adapter,new GraniteEmbeddingProgram(model,options),sessionOptions);
    }
    public static EncoderSession CreateGraniteEmbeddingSession(this LoadedModel model,EncoderOptions? options=null)
        =>EncoderSession.Create(model,Adapter,new GraniteEmbeddingProgram(model,options));
}

public sealed class GraniteEmbeddingProgram : EncoderProgram
{
    public GraniteEmbeddingProgram(LoadedModel model,EncoderOptions? options=null,IEncoderObserver? observer=null)
        :base(model,"granite",options,observer) { }
}
