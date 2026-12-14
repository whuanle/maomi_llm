using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Inference;
using Maomi.Runtime.Models.Embedding.Encoders;

namespace Maomi.Runtime.Models.Embedding.MultilingualE5;

public static class MultilingualE5EmbeddingRuntime
{
    private static readonly EncoderAdapter Instance=new("multilinguale5");
    public static ModelAdapter Adapter=>Instance;
    public static EncoderDefinition Definition=>Instance.Definition;
    public static InferenceSession<string,EmbeddingResult> CreateMultilingualE5EmbeddingSession(this InferenceRuntime runtime,LoadedModel model,
        EncoderOptions? options=null,InferenceSessionOptions? sessionOptions=null)
    {
        ArgumentNullException.ThrowIfNull(runtime);
        if(sessionOptions?.KvCacheLayout is not null)throw new ArgumentException("Encoder has no cross-request KV.",nameof(sessionOptions));
        return runtime.CreateSession(model,Adapter,new MultilingualE5EmbeddingProgram(model,options),sessionOptions);
    }
    public static EncoderSession CreateMultilingualE5EmbeddingSession(this LoadedModel model,EncoderOptions? options=null)
        =>EncoderSession.Create(model,Adapter,new MultilingualE5EmbeddingProgram(model,options));
}

public sealed class MultilingualE5EmbeddingProgram : EncoderProgram
{
    public MultilingualE5EmbeddingProgram(LoadedModel model,EncoderOptions? options=null,IEncoderObserver? observer=null)
        :base(model,"multilinguale5",options,observer) { }
}
