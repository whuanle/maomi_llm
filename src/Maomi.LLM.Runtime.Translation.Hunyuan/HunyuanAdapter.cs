using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

/// <summary>Registers the pinned Hy-MT3 BF16 and quantized GGUF loader and model-owned tokenizer constants.</summary>
public static partial class HunyuanTranslationRuntime
{
    internal static readonly HunyuanAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;

    public static ModelHandle<HunyuanTranslationSession> Load(string path, CancellationToken cancellationToken = default)
        => ModelHandle<HunyuanTranslationSession>.Load(path,
            new() { MaxControlledBytes = 8L << 30, MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount) },
            new(Adapter), model => model.CreateHunyuanTranslationSession(), cancellationToken);

    public static string Translate(this ModelHandle<HunyuanTranslationSession> translator, string text,
        string sourceLanguage = "en", string targetLanguage = "zh", CancellationToken cancellationToken = default)
        => translator.Session.Run(new(text, sourceLanguage, targetLanguage), cancellationToken).Text;
}

internal sealed class HunyuanAdapter() : ModelAdapter<HunyuanProfile, HunyuanConstants>("maomihunyuan", 2 * 1024 * 1024, 1)
{
    public override string SafetensorsModelType => "hunyuan_v1_dense";
    protected override HunyuanProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken) =>
        HunyuanProfile.Validate(context, cancellationToken);
    protected override HunyuanConstants BuildConstants(HunyuanProfile profile, ModelLoadContext context, CancellationToken cancellationToken) =>
        new(profile, context, cancellationToken);
}
