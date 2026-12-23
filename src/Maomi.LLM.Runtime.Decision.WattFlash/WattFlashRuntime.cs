using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Decision.WattFlash;

public static class WattFlashRuntime
{
    public static DecisionModel Load(string path, CancellationToken cancellationToken = default)
        => new(ModelHandle<DecisionSession>.Load(path, CreateEngineOptions(), new(Adapter),
            model => model.CreateWattFlashSession(), cancellationToken));

    private static readonly WattFlashAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;
    public static string ModelSha256 => WattFlashDefinition.ModelSha256;
    public static EngineOptions CreateEngineOptions() => new()
    {
        MaxControlledBytes = 2L * 1024 * 1024 * 1024,
        MaxSessions = 4,
        CpuKernels = new() { AllowFp32Accumulation = true },
        MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount),
        SafetensorsConfigFile = WattFlashDefinition.NativeConfigFile
    };
    public static InferenceSession<DecisionWork, DecisionOutput> CreateWattFlashInferenceSession(this LoadedModel model, InferenceRuntime runtime, InferenceSessionOptions? options = null)
    {
        if (options?.KvCacheLayout is not null) throw new ArgumentException("Watt Flash has no persistent KV.", nameof(options));
        return runtime.CreateSession(model, Adapter, new WattFlashProgram(model), options);
    }
    public static DecisionSession CreateWattFlashSession(this LoadedModel model, InferenceRuntime? runtime = null)
        => new(model, Adapter, new WattFlashProgram(model), runtime);
}
internal sealed class WattFlashAdapter() : ModelAdapter<ClosedDecisionProfile, DecisionModelConstants>(WattFlashDefinition.Architecture, 256 * 1024 * 1024, 256)
{
    public override string? SafetensorsModelType => "modernbert";
    protected override ClosedDecisionProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken)
        => context.Document.FileFormat == Maomi.LLM.Runtime.ModelFileFormat.Safetensors
            ? ClosedDecisionProfile.ValidateNative(context, WattFlashDefinition.Profile, WattFlashDefinition.NativeConfigFile, WattFlashDefinition.NativeConfigSha256,
                WattFlashDefinition.NativeTokenizerFile, WattFlashDefinition.TokenizerSha256, WattFlashDefinition.Specs, WattFlashDefinition.NativeTypes, cancellationToken, WattFlashDefinition.SourceSha256, WattFlashDefinition.NativeWattConfigSha256, maximumTokens: 8192)
            : ClosedDecisionProfile.Validate(context, WattFlashDefinition.Profile, WattFlashDefinition.SourceSha256, WattFlashDefinition.Revision,
            WattFlashDefinition.TokenizerSha256, WattFlashDefinition.Specs, cancellationToken, maximumTokens: 8192);
    protected override DecisionModelConstants BuildConstants(ClosedDecisionProfile profile, ModelLoadContext context, CancellationToken cancellationToken)
        => DecisionModelConstants.Build(profile, context, WattFlashDefinition.TokenizerSha256, true, cancellationToken);
}
