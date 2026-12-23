using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

/// <summary>Registers the pinned PLaMo BF16 and quantized GGUF loader and model-owned tokenizer constants.</summary>
public static partial class PlamoTranslationRuntime
{
    internal static readonly PlamoAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;

    /// <summary>Counts the exact formatted prompt with the loaded tokenizer, applying the same input limits as translation.</summary>
    public static int CountPlamoInputTokens(this LoadedModel model, PlamoTranslationRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();
        using var lease = model.AcquireSessionLease(Instance);
        int count = 0;
        lease.WithConstants((constants, _) => count = constants.Tokenizer.Prepare(
            request.Source, request.SourceLanguage, request.TargetLanguage, ct: cancellationToken).InputIds.Length, 0);
        return count;
    }

    public static ModelHandle<PlamoTranslationSession> Load(string path, CancellationToken cancellationToken = default)
        => ModelHandle<PlamoTranslationSession>.Load(path,
            new() { MaxControlledBytes = 8L << 30, MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount) },
            new(Adapter), model => model.CreatePlamoTranslationSession(), cancellationToken);

    public static string Translate(this ModelHandle<PlamoTranslationSession> translator, string text,
        string sourceLanguage = "en", string targetLanguage = "zh-hans", CancellationToken cancellationToken = default)
        => translator.Session.Run(new(text, sourceLanguage, targetLanguage), cancellationToken).Text;
}

internal sealed class PlamoAdapter() : ModelAdapter<PlamoProfile, PlamoConstants>("maomiplamo", 2 * 1024 * 1024, 1)
{
    public override string SafetensorsModelType => "plamo3";
    protected override PlamoProfile? Validate(ModelValidationContext context, CancellationToken cancellationToken) =>
        PlamoProfile.Validate(context, cancellationToken);
    protected override PlamoConstants BuildConstants(PlamoProfile profile, ModelLoadContext context, CancellationToken cancellationToken) =>
        new(profile, context, cancellationToken);
}
