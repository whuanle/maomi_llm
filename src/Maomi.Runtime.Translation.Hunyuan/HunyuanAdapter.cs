using Maomi.Runtime.Extensibility;

namespace Maomi.Runtime.Models.Translation.Hunyuan;

/// <summary>Registers the pinned Hy-MT3 BF16 and quantized GGUF loader and model-owned tokenizer constants.</summary>
public static partial class HunyuanTranslationRuntime
{
    internal static readonly HunyuanAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;
}

internal sealed class HunyuanAdapter() : ModelAdapter<HunyuanProfile, HunyuanConstants>("maomihunyuan", 2 * 1024 * 1024, 1)
{
    public override string SafetensorsModelType => "hunyuan_v1_dense";
    protected override HunyuanProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken) =>
        HunyuanProfile.Validate(context, cancellationToken);
    protected override HunyuanConstants BuildConstants(HunyuanProfile profile, ModelLoadContext context, CancellationToken cancellationToken) =>
        new(profile, context, cancellationToken);
}
