using Maomi.Runtime.Extensibility;

namespace Maomi.Runtime.Models.Translation.IndexTranslate;

/// <summary>Explicit Index-only registration. The source qwen3_5 type also belongs to OCR;
/// construct a registry containing this adapter alone.</summary>
public static partial class IndexTranslateRuntime
{
    internal static readonly IndexTranslateAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;
}

internal sealed class IndexTranslateAdapter() : ModelAdapter<IndexTranslateProfile, IndexTranslateConstants>("maomiindextranslate", 8 * 1024 * 1024, 1)
{
    public override string SafetensorsModelType => "qwen3_5";
    protected override IndexTranslateProfile? Validate(ModelValidationContext context, CancellationToken ct) => IndexTranslateProfile.Validate(context, ct);
    protected override IndexTranslateConstants BuildConstants(IndexTranslateProfile profile, ModelLoadContext context, CancellationToken ct) => new(profile, context, ct);
}
