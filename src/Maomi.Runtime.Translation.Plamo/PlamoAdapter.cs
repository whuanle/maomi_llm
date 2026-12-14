using Maomi.Runtime.Extensibility;

namespace Maomi.Runtime.Models.Translation.Plamo;

/// <summary>Registers the pinned PLaMo BF16 and quantized GGUF loader and model-owned tokenizer constants.</summary>
public static partial class PlamoTranslationRuntime
{
    internal static readonly PlamoAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;
}

internal sealed class PlamoAdapter() : ModelAdapter<PlamoProfile, PlamoConstants>("maomiplamo", 2 * 1024 * 1024, 1)
{
    public override string SafetensorsModelType => "plamo3";
    protected override PlamoProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken) =>
        PlamoProfile.Validate(context, cancellationToken);
    protected override PlamoConstants BuildConstants(PlamoProfile profile, ModelLoadContext context, CancellationToken cancellationToken) =>
        new(profile, context, cancellationToken);
}


