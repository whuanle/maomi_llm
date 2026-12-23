using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

public static class JevOsRuntime
{
    internal static readonly JevOsAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;
    public static ModelHandle<JevOsSession> Load(string path, CancellationToken cancellationToken = default)
        => ModelHandle<JevOsSession>.Load(path, CreateEngineOptions(), new(Adapter), CreateJevOsSession, cancellationToken);

    /// <summary>Check the selected CPU policy before loading a model for INT8 sessions.</summary>
    public static bool SupportsInt8Activations(CpuKernelDispatch cpu)
    {
        ArgumentNullException.ThrowIfNull(cpu);
        return JevOsInt8Projection.Supported(cpu);
    }

    /// <summary>Use signed 8-bit activations for Q4_K projections. Probabilities can differ from Load.</summary>
    public static ModelHandle<JevOsSession> LoadWithInt8Activations(string path, CancellationToken cancellationToken = default)
        => ModelHandle<JevOsSession>.Load(path, CreateEngineOptions(), new(Adapter), CreateJevOsInt8Session, cancellationToken);

    /// <summary>Requires AVX-VNNI, AVX2 and FMA with .NET 10 or later.</summary>
    public static JevOsSession CreateJevOsInt8Session(this LoadedModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        JevOsInt8Projection.RequireSupport(model.Kernels);
        return JevOsSession.Create(model, int8: true);
    }

    public static JevOsResult Run(this ModelHandle<JevOsSession> model, string evidence, string question,
        CancellationToken cancellationToken = default) => model.Session.Run(evidence, question, cancellationToken);

    public const int MaximumPromptTokens = 512;
    public const int MaximumInputUtf8Bytes = 32768;
    internal const string ModelVersion = "v4";
    public const string ModelSha256 = "6303272b640dfd97f37b2a204ead7915cc799b09de18a6a9d1c7659c94ce53a0";

    /// <summary>Explicit module policy, including room for the actual tokenizer metadata; does not change Core defaults.</summary>
    public static EngineOptions CreateEngineOptions() => new()
    {
        MaxControlledBytes = 2L * 1024 * 1024 * 1024,
        MaxSessions = 4,
        MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount),
        GgufReadLimits = new GgufReadLimits { MaxMetadataBytes = 128L * 1024 * 1024 }
    };

    public static JevOsSession CreateJevOsSession(this LoadedModel model) => JevOsSession.Create(model);

    /// <summary>Compatibility facade sharing the caller-owned runtime, budget, workers and CPU scheduler.</summary>
    public static JevOsSession CreateJevOsSession(this LoadedModel model, InferenceRuntime runtime) => JevOsSession.Create(model, runtime);

    /// <summary>Creates a lightweight Core session. JevOS does not use cross-request KV.</summary>
    public static InferenceSession<JevOsRequest, JevOsOutput> CreateJevOsInferenceSession(this LoadedModel model,
        InferenceRuntime runtime, InferenceSessionOptions? options = null)
        => CreateInferenceSession(model, runtime, options, false);

    /// <summary>Creates a task session with signed INT8 activations on AVX-VNNI hardware.</summary>
    public static InferenceSession<JevOsRequest, JevOsOutput> CreateJevOsInt8InferenceSession(this LoadedModel model,
        InferenceRuntime runtime, InferenceSessionOptions? options = null)
        => CreateInferenceSession(model, runtime, options, true);

    private static InferenceSession<JevOsRequest, JevOsOutput> CreateInferenceSession(LoadedModel model,
        InferenceRuntime runtime, InferenceSessionOptions? options, bool int8)
    {
        ArgumentNullException.ThrowIfNull(model); ArgumentNullException.ThrowIfNull(runtime);
        if (options?.KvCacheLayout is not null) throw new ArgumentException("JevOS does not retain cross-request KV.", nameof(options));
        if (int8) JevOsInt8Projection.RequireSupport(model.Kernels);
        return runtime.CreateSession(model, Adapter, new JevOsInferenceProgram(model.Kernels, model.CpuScheduler, int8), options);
    }
}

internal sealed class JevOsAdapter() : ModelAdapter<JevOsProfile, JevOsConstants>("llama", 8 * 1024 * 1024, 512)
{
    protected override JevOsProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken) =>
        JevOsProfile.Validate(context, cancellationToken);
    protected override JevOsConstants BuildConstants(JevOsProfile profile, ModelLoadContext context, CancellationToken cancellationToken) =>
        JevOsConstants.Build(profile, context, cancellationToken);
}
