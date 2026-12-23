using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

/// <summary>Explicit Index-only registration. The source qwen3_5 type also belongs to OCR;
/// construct a registry containing this adapter alone.</summary>
public static partial class IndexTranslateRuntime
{
    internal static readonly IndexTranslateAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;

    /// <summary>Counts the exact formatted prompt with the loaded tokenizer, applying the same input limits as translation.</summary>
    public static int CountIndexTranslateInputTokens(this LoadedModel model, IndexTranslateTranslationRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();
        using var lease = model.AcquireSessionLease(Instance);
        int count = 0;
        lease.WithConstants((constants, _) => count = constants.Tokenizer.Prepare(
            request.Source, request.SourceLanguage, request.TargetLanguage, ct: cancellationToken).PromptIds.Length, 0);
        return count;
    }

    public static ModelHandle<IndexTranslateTranslationSession> Load(string path, CancellationToken cancellationToken = default)
        => ModelHandle<IndexTranslateTranslationSession>.Load(path,
            new() { MaxControlledBytes = 8L << 30, MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount) },
            new(Adapter), model => model.CreateIndexTranslateTranslationSession(), cancellationToken);

    public static string Translate(this ModelHandle<IndexTranslateTranslationSession> translator, string text,
        string sourceLanguage = "en", string targetLanguage = "zh", CancellationToken cancellationToken = default)
        => translator.Session.Run(new(text, sourceLanguage, targetLanguage), cancellationToken).Text;
}

internal sealed class IndexTranslateAdapter() : ModelAdapter<IndexTranslateProfile, IndexTranslateConstants>("maomiindextranslate", 8 * 1024 * 1024, 1)
{
    public override string SafetensorsModelType => "qwen3_5";
    protected override IndexTranslateProfile? Validate(ModelValidationContext context, CancellationToken ct) => IndexTranslateProfile.Validate(context, ct);
    protected override IndexTranslateConstants BuildConstants(IndexTranslateProfile profile, ModelLoadContext context, CancellationToken ct) => new(profile, context, ct);
}
