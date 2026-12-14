using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Models.Embedding.E5;
using Maomi.LLM.Runtime.Models.Embedding.Gte;

namespace Maomi.LLM.Embedding.Families.Tests;

internal static class FamilyHost
{
    internal static readonly string[] Models = ["bge-small-en-v1.5", "bge-small-zh-v1.5", "e5-small-v2", "gte-small"];
    internal static string Family(string id) => id.Split('-')[0];
    internal static ModelAdapter Adapter(string id) => Family(id) switch
    { "bge" => BgeEmbeddingRuntime.Adapter, "e5" => E5EmbeddingRuntime.Adapter, "gte" => GteEmbeddingRuntime.Adapter, _ => throw new ArgumentException("Unknown family.") };
    internal static EngineOptions Options(CpuKernelMode mode = CpuKernelMode.Auto, int cpus = 2) => new()
    { MaxControlledBytes = 1024L * 1024 * 1024, MaxSessions = 8, MaxCpuConcurrency = cpus, CpuKernels = new() { Mode = mode, Fma = FmaMode.Disabled } };
    internal static ModelLoader Loader(string id, EngineOptions? options = null, MemoryBudget? shared = null)
        => new(options ?? Options(), shared, new ModelAdapterRegistry(Adapter(id)));
    internal static BertEmbeddingProgram Program(LoadedModel model, string id, BertEmbeddingOptions? options = null, IBertEmbeddingObserver? observer = null) => Family(id) switch
    { "bge" => new BgeEmbeddingProgram(model, options, observer), "e5" => new E5EmbeddingProgram(model, options, observer), "gte" => new GteEmbeddingProgram(model, options, observer), _ => throw new ArgumentException("Unknown family.") };
    internal static BertEmbeddingSession Sync(LoadedModel model, string id, BertEmbeddingOptions? options = null) => Family(id) switch
    { "bge" => model.CreateBgeEmbeddingSession(options), "e5" => model.CreateE5EmbeddingSession(options), "gte" => model.CreateGteEmbeddingSession(options), _ => throw new ArgumentException("Unknown family.") };
    internal static InferenceSession<string, EmbeddingResult> Async(InferenceRuntime runtime, LoadedModel model, string id,
        BertEmbeddingOptions? options = null, InferenceSessionOptions? sessionOptions = null) => Family(id) switch
    { "bge" => runtime.CreateBgeEmbeddingSession(model, options, sessionOptions), "e5" => runtime.CreateE5EmbeddingSession(model, options, sessionOptions),
        "gte" => runtime.CreateGteEmbeddingSession(model, options, sessionOptions), _ => throw new ArgumentException("Unknown family.") };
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
