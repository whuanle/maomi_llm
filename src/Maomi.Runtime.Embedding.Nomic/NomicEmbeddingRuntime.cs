using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Inference;
using Maomi.Runtime.Models.Embedding.Encoders;

namespace Maomi.Runtime.Models.Embedding.Nomic;

public static class NomicEmbeddingRuntime
{
    private static readonly EncoderAdapter Instance=new("nomic");
    public static ModelAdapter Adapter=>Instance;
    public static EncoderDefinition Definition=>Instance.Definition;
    public static InferenceSession<string,EmbeddingResult> CreateNomicEmbeddingSession(this InferenceRuntime runtime,LoadedModel model,
        EncoderOptions? options=null,InferenceSessionOptions? sessionOptions=null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if(sessionOptions?.KvCacheLayout is not null)throw new ArgumentException("Encoder has no cross-request KV.",nameof(sessionOptions));
        return runtime.CreateSession(model,Adapter,new NomicEmbeddingProgram(model,options),sessionOptions);
    }
    public static EncoderSession CreateNomicEmbeddingSession(this LoadedModel model,EncoderOptions? options=null)
        =>EncoderSession.Create(model,Adapter,new NomicEmbeddingProgram(model,options));
}

public sealed class NomicEmbeddingProgram : EncoderProgram
{
    public NomicEmbeddingProgram(LoadedModel model,EncoderOptions? options=null,IEncoderObserver? observer=null)
        :base(model,"nomic",options,observer) { }
}
