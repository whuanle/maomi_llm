using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Inference;

#if JEVOS_V5
namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
namespace Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

public static class JevOsRuntime
{
    internal static readonly JevOsAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;
    public static ModelHandle<JevOsSession> Load(string path, CancellationToken cancellationToken = default)
        => ModelHandle<JevOsSession>.Load(path, CreateEngineOptions(), new(Adapter), CreateJevOsSession, cancellationToken);

    public static JevOsResult Run(this ModelHandle<JevOsSession> model, string evidence, string question,
        CancellationToken cancellationToken = default) => model.Session.Run(evidence, question, cancellationToken);

    public const int MaximumPromptTokens = 512;
    public const int MaximumInputUtf8Bytes = 32768;
#if JEVOS_V5
    internal const string ModelVersion = "v5";
    public const string ModelSha256 = "f20f77d2d49c8863fe23a04c1bd237139182bdc97bd2dfc2275f48ad5e4091fa";
#else
    internal const string ModelVersion = "v4";
    public const string ModelSha256 = "7fbb74c20533447d9d01a6642315badf112229551eb48192ff7047e64e5cc76c";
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
