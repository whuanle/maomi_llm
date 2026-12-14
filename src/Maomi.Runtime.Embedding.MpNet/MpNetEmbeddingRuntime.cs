using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Inference;
using Maomi.Runtime.Models.Embedding.Encoders;

namespace Maomi.Runtime.Models.Embedding.MpNet;

public static class MpNetEmbeddingRuntime
{
    private static readonly EncoderAdapter Instance=new("mpnet");
    public static ModelAdapter Adapter=>Instance;
    public static EncoderDefinition Definition=>Instance.Definition;
    public static InferenceSession<string,EmbeddingResult> CreateMpNetEmbeddingSession(this InferenceRuntime runtime,LoadedModel model,
        EncoderOptions? options=null,InferenceSessionOptions? sessionOptions=null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if(sessionOptions?.KvCacheLayout is not null)throw new ArgumentException("Encoder has no cross-request KV.",nameof(sessionOptions));
        return runtime.CreateSession(model,Adapter,new MpNetEmbeddingProgram(model,options),sessionOptions);
    }
    public static EncoderSession CreateMpNetEmbeddingSession(this LoadedModel model,EncoderOptions? options=null)
        =>EncoderSession.Create(model,Adapter,new MpNetEmbeddingProgram(model,options));
}

public sealed class MpNetEmbeddingProgram : EncoderProgram
{
    public MpNetEmbeddingProgram(LoadedModel model,EncoderOptions? options=null,IEncoderObserver? observer=null)
        :base(model,"mpnet",options,observer) { }
}
