using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;

namespace Maomi.LLM.Runtime.Models.Embedding.Nomic;

public static class NomicEmbeddingRuntime
{
    /// <summary>Loads one reusable text encoder. The returned encoder owns the model and its session.</summary>
    public static EmbeddingModel Load(string path, EncoderOptions? options = null, CancellationToken cancellationToken = default)
    {
        var handle = ModelHandle<IEmbeddingSession>.Load(path, new() { MaxControlledBytes = 2L << 30 },
            new(Adapter), model => model.CreateNomicEmbeddingSession(options), cancellationToken);
        return new(handle.Session, handle);
    }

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
