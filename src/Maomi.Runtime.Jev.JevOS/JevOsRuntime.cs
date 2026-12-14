using Maomi.Runtime.Extensibility;
using Maomi.Runtime.Formats.Gguf;
using Maomi.Runtime.Inference;

namespace Maomi.Runtime.Models.Jev.JevOS;

public static class JevOsRuntime
{
    internal static readonly JevOsAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;
    public const int MaximumPromptTokens = 512;
    public const int MaximumInputUtf8Bytes = 32768;
    public const string ModelSha256 = "7fbb74c20533447d9d01a6642315badf112229551eb48192ff7047e64e5cc76c";

#if JEVOS_V4
    public const string Q4ModelSha256 = "6303272b640dfd97f37b2a204ead7915cc799b09de18a6a9d1c7659c94ce53a0";
#endif

    /// <summary>Explicit module policy, including room for the actual tokenizer metadata; does not change Core defaults.</summary>
    public static EngineOptions CreateEngineOptions() => new()
    {
        MaxControlledBytes = 2L * 1024 * 1024 * 1024,
        MaxSessions = 4,
        GgufReadLimits = new GgufReadLimits { MaxMetadataBytes = 128L * 1024 * 1024 }
    };

    public static JevOsSession CreateJevOsSession(this LoadedModel model) => JevOsSession.Create(model);

    /// <summary>Compatibility facade sharing the caller-owned runtime, budget, workers and CPU scheduler.</summary>
    public static JevOsSession CreateJevOsSession(this LoadedModel model, InferenceRuntime runtime) => JevOsSession.Create(model, runtime);

    /// <summary>Creates a lightweight Core session. JevOS does not use cross-request KV.</summary>
    public static InferenceSession<JevOsRequest, JevOsOutput> CreateJevOsInferenceSession(this LoadedModel model,
        InferenceRuntime runtime, InferenceSessionOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(model); ArgumentNullException.ThrowIfNull(runtime);
        if (options?.KvCacheLayout is not null) throw new ArgumentException("JevOS does not retain cross-request KV.", nameof(options));
        return runtime.CreateSession(model, Adapter, new JevOsInferenceProgram(model.Kernels, model.CpuScheduler), options);
    }
}

internal sealed class JevOsAdapter() : ModelAdapter<JevOsProfile, JevOsConstants>("llama", 8 * 1024 * 1024, 512)
{
    protected override JevOsProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken) =>
        JevOsProfile.Validate(context, cancellationToken);
    protected override JevOsConstants BuildConstants(JevOsProfile profile, ModelLoadContext context, CancellationToken cancellationToken) =>
        JevOsConstants.Build(profile, context, cancellationToken);
}
