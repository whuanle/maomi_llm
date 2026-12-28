using Maomi.LLM.Runtime.Extensibility;
namespace Maomi.LLM.Runtime.Models.Translation.Marian;
/// <summary>Pure C# CPU Marian English to Simplified Chinese translation.</summary>
public static class MarianTranslationRuntime
{
    internal static readonly MarianAdapter Instance = new();
    public static ModelAdapter Adapter => Instance;
    /// <summary>Reserve an interleaved F16 decoder copy on AVX2/FMA. Register instead of Adapter.</summary>
    public static ModelAdapter PackedAdapter { get; } = new MarianAdapter(packDecoder: true);
    /// <summary>Share F32 vocabulary projections on AVX2 and group decoder steps with one projection thread when active requests exceed CPU permits.</summary>
    public static ModelAdapter BatchedAdapter { get; } = new MarianAdapter(batchVocabulary: true);
    /// <summary>Use batched FP32 translation with a bounded vocabulary search on AVX-VNNI/FMA (.NET 10+).
    /// Reserves an additional 33 MiB for the index. Other platforms use the batched path.</summary>
    public static ModelAdapter FilteredAdapter { get; } = new MarianAdapter(batchVocabulary: true, filterVocabulary: true);

    /// <summary>Load a reusable translator. F32 models use the bounded vocabulary index on AVX-VNNI/FMA (.NET 10+).</summary>
    public static MarianTranslator Load(string path, CancellationToken cancellationToken = default)
    {
        // Profile validation enables the index only for F32, using the same GGUF read.
        var adapter = VocabularyFilter.StorageBytes(MarianVocabularyBatch.HiddenSize, MarianVocabularyBatch.Columns) != 0
            ? FilteredAdapter : Adapter;
        return new(ModelHandle<MarianTranslationSession>.Load(path, new() { MaxControlledBytes = 1L << 30 },
            new(adapter), model => model.CreateMarianTranslationSession(), cancellationToken));
    }

    public static MarianTranslationSession CreateMarianTranslationSession(this LoadedModel model, MarianTranslationSessionOptions? options = null)
        => MarianTranslationSession.Create(model, options ?? new());
    /// <summary>Creates a lightweight reusable independent-request facade; the caller owns the shared runtime.</summary>
    public static MarianTranslationInferenceSession CreateMarianTranslationSession(this Maomi.LLM.Runtime.Inference.InferenceRuntime runtime,
        LoadedModel model, MarianTranslationSessionOptions? options = null, string? conversationId = null)
        => new(runtime, model, new MarianTranslationProgram(model, options), conversationId);
}

internal sealed class MarianAdapter(bool packDecoder = false, bool batchVocabulary = false, bool filterVocabulary = false)
    : ModelAdapter<MarianProfile, MarianConstants>("maomimarian", 4 * 1024 * 1024, 512)
{
    internal bool FilterVocabulary => filterVocabulary;
    protected override MarianProfile? Validate(ModelValidationContext context, CancellationToken ct) => MarianProfile.Validate(context, ct, this, packDecoder, batchVocabulary);
    protected override MarianConstants BuildConstants(MarianProfile profile, ModelLoadContext context, CancellationToken ct) => new(context, ct, profile);
}
