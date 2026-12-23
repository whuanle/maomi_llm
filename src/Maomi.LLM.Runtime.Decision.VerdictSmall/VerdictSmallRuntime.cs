using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

public static class VerdictSmallRuntime
{
    public static DecisionModel Load(string path, CancellationToken cancellationToken = default)
        => new(ModelHandle<DecisionSession>.Load(path, CreateEngineOptions(), new(Adapter),
            model => model.CreateVerdictSmallSession(), cancellationToken));

    private static readonly VerdictSmallAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;
    public static string ModelSha256 => VerdictSmallDefinition.ModelSha256;
    public static EngineOptions CreateEngineOptions() => new()
    {
        MaxControlledBytes = 2L * 1024 * 1024 * 1024,
        CpuKernels = new() { AllowFp32Accumulation = true },
        MaxSessions = 4,
        MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount)
    };
    public static InferenceSession<DecisionWork, DecisionOutput> CreateVerdictSmallInferenceSession(this LoadedModel model, InferenceRuntime runtime, InferenceSessionOptions? options = null)
    {
        if (options?.KvCacheLayout is not null) throw new ArgumentException("Verdict Small has no persistent KV.", nameof(options));
        return runtime.CreateSession(model, Adapter, new VerdictSmallProgram(model), options);
    }
    public static DecisionSession CreateVerdictSmallSession(this LoadedModel model, InferenceRuntime? runtime = null)
        => new(model, Adapter, new VerdictSmallProgram(model), runtime);
}
internal sealed class VerdictSmallAdapter() : ModelAdapter<ClosedDecisionProfile, DecisionModelConstants>(VerdictSmallDefinition.Architecture, 256 * 1024 * 1024, 256)
{
    public override string? SafetensorsModelType => "bert";
    protected override ClosedDecisionProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken)
        => context.Document.FileFormat == Maomi.LLM.Runtime.ModelFileFormat.Safetensors
            ? ClosedDecisionProfile.ValidateNative(context, VerdictSmallDefinition.Profile, VerdictSmallDefinition.NativeConfigFile, VerdictSmallDefinition.NativeConfigSha256,
                VerdictSmallDefinition.NativeTokenizerFile, VerdictSmallDefinition.TokenizerSha256, VerdictSmallDefinition.Specs, VerdictSmallDefinition.NativeTypes, cancellationToken, VerdictSmallDefinition.SourceSha256)
            : ClosedDecisionProfile.Validate(context, VerdictSmallDefinition.Profile, VerdictSmallDefinition.SourceSha256, VerdictSmallDefinition.Revision,
            VerdictSmallDefinition.TokenizerSha256, VerdictSmallDefinition.Specs, cancellationToken);
    protected override DecisionModelConstants BuildConstants(ClosedDecisionProfile profile, ModelLoadContext context, CancellationToken cancellationToken)
        => DecisionModelConstants.Build(profile, context, VerdictSmallDefinition.TokenizerSha256, false, cancellationToken);
}
