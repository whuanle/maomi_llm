using Maomi.LLM.Runtime.Extensibility;
namespace Maomi.LLM.Runtime.Models.Translation.Marian;
/// <summary>Pure C# CPU Marian English to Simplified Chinese translation.</summary>
public static class MarianTranslationRuntime
{
    internal static readonly MarianAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;
    public static MarianTranslator Load(string path, CancellationToken cancellationToken = default)
        => new(ModelHandle<MarianTranslationSession>.Load(path, new() { MaxControlledBytes = 1L << 30 },
            new(Adapter), model => model.CreateMarianTranslationSession(), cancellationToken));
    public static MarianTranslationSession CreateMarianTranslationSession(this LoadedModel model, MarianTranslationSessionOptions? options = null)
        => MarianTranslationSession.Create(model, options ?? new());
    /// <summary>Creates a lightweight reusable independent-request facade; the caller owns the shared runtime.</summary>
    public static MarianTranslationInferenceSession CreateMarianTranslationSession(this Maomi.LLM.Runtime.Inference.InferenceRuntime runtime,
        LoadedModel model, MarianTranslationSessionOptions? options = null, string? conversationId = null)
        => new(runtime, model, new MarianTranslationProgram(model, options), conversationId);
}

internal sealed class MarianAdapter() : ModelAdapter<MarianProfile, MarianConstants>("maomimarian", 4 * 1024 * 1024, 512)
{
    protected override MarianProfile? Validate(ModelValidationContext context, CancellationToken ct) => MarianProfile.Validate(context, ct);
    protected override MarianConstants BuildConstants(MarianProfile profile, ModelLoadContext context, CancellationToken ct) => new(context, ct);
}
