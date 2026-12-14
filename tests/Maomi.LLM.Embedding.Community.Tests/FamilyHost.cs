using Maomi.LLM.Runtime.Models.Embedding.MultilingualMiniLM;
using Maomi.LLM.Runtime.Models.Embedding.MpNet;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualE5;
using Maomi.LLM.Runtime.Models.Embedding.Nomic;
using Maomi.LLM.Runtime.Models.Embedding.Granite;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;




namespace Maomi.LLM.Embedding.Community.Tests;

internal static class FamilyHost
{
    internal static readonly string[] Models = ["paraphrase-multilingual-MiniLM-L12-v2", "all-mpnet-base-v2", "multilingual-e5-small", "nomic-embed-text-v1.5", "granite-embedding-small-english-r2"];
    internal static string Family(string id) => id switch { "paraphrase-multilingual-MiniLM-L12-v2" => "multilingualminilm", "all-mpnet-base-v2" => "mpnet", "multilingual-e5-small" => "multilinguale5", "nomic-embed-text-v1.5" => "nomic", "granite-embedding-small-english-r2" => "granite", _=>throw new ArgumentException("Unknown model.") };
    internal static ModelAdapter Adapter(string id) => Family(id) switch { "multilingualminilm" => MultilingualMiniLMEmbeddingRuntime.Adapter, "mpnet" => MpNetEmbeddingRuntime.Adapter, "multilinguale5" => MultilingualE5EmbeddingRuntime.Adapter, "nomic" => NomicEmbeddingRuntime.Adapter, "granite" => GraniteEmbeddingRuntime.Adapter, _ => throw new ArgumentException("Unknown family.") };
    internal static EngineOptions Options(CpuKernelMode mode=CpuKernelMode.Auto,int cpus=2)=>new()
    { MaxControlledBytes=3L*1024*1024*1024,MaxSessions=8,MaxCpuConcurrency=cpus,CpuKernels=new(){Mode=mode,Fma=FmaMode.Disabled} };
    internal static ModelLoader Loader(string id,EngineOptions? options=null,MemoryBudget? shared=null)
        =>new(options??Options(),shared,new ModelAdapterRegistry(Adapter(id)));
    internal static EncoderProgram Program(LoadedModel model,string id,EncoderOptions? options=null,IEncoderObserver? observer=null)=>Family(id) switch { "multilingualminilm" => new MultilingualMiniLMEmbeddingProgram(model,options,observer), "mpnet" => new MpNetEmbeddingProgram(model,options,observer), "multilinguale5" => new MultilingualE5EmbeddingProgram(model,options,observer), "nomic" => new NomicEmbeddingProgram(model,options,observer), "granite" => new GraniteEmbeddingProgram(model,options,observer), _ => throw new ArgumentException("Unknown family.") };
    internal static EncoderSession Sync(LoadedModel model,string id,EncoderOptions? options=null)=>Family(id) switch { "multilingualminilm" => model.CreateMultilingualMiniLMEmbeddingSession(options), "mpnet" => model.CreateMpNetEmbeddingSession(options), "multilinguale5" => model.CreateMultilingualE5EmbeddingSession(options), "nomic" => model.CreateNomicEmbeddingSession(options), "granite" => model.CreateGraniteEmbeddingSession(options), _ => throw new ArgumentException("Unknown family.") };
    internal static InferenceSession<string,EmbeddingResult> Async(InferenceRuntime runtime,LoadedModel model,string id,EncoderOptions? options=null,InferenceSessionOptions? sessionOptions=null)=>Family(id) switch { "multilingualminilm" => runtime.CreateMultilingualMiniLMEmbeddingSession(model,options,sessionOptions), "mpnet" => runtime.CreateMpNetEmbeddingSession(model,options,sessionOptions), "multilinguale5" => runtime.CreateMultilingualE5EmbeddingSession(model,options,sessionOptions), "nomic" => runtime.CreateNomicEmbeddingSession(model,options,sessionOptions), "granite" => runtime.CreateGraniteEmbeddingSession(model,options,sessionOptions), _ => throw new ArgumentException("Unknown family.") };
    internal static readonly TimeSpan Watchdog = TimeSpan.FromSeconds(60);
    internal static T Join<T>(Task<T> task) => task.WaitAsync(Watchdog).GetAwaiter().GetResult();
    internal static void Join(ValueTask task) => task.AsTask().WaitAsync(Watchdog).GetAwaiter().GetResult();
    internal static void Require(bool value, string message) { if (!value) throw new InvalidDataException(message); }
    internal static void Code(Action action, EngineError code)
    {
        try { action(); } catch (EngineException e) when (e.Code == code) { return; }
        throw new InvalidDataException($"Expected {code}.");
    }
    internal static double Cosine(IReadOnlyList<float> x, IReadOnlyList<float> y)
    {
        Require(x.Count == y.Count, "Vector shape."); double dot = 0, a = 0, b = 0;
        for (int i = 0; i < x.Count; i++) { dot += (double)x[i] * y[i]; a += (double)x[i] * x[i]; b += (double)y[i] * y[i]; }
        return dot / Math.Sqrt(a * b);
    }
}
