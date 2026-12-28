using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

/// <summary>Registers the native CPU M2M100 family with the host's model loader.</summary>
public static partial class M2M100TranslationRuntime
{
    internal static readonly M2M100Adapter Instance = new();
    public static ModelAdapter Adapter => Instance;
    /// <summary>Reserve a compact, bit-exact decoder copy on AVX2/FMA. Register instead of Adapter.</summary>
    public static ModelAdapter PackedAdapter { get; } = new M2M100Adapter(packDecoder: true);

    /// <summary>Pack decoder weights and share vocabulary reads on AVX2/FMA. Single-threaded sessions can also share decoder projections under load.</summary>
    public static ModelAdapter BatchedAdapter { get; } = new M2M100Adapter(packDecoder: true, batchVocabulary: true);

    /// <summary>Use batched translation with a bounded vocabulary search on AVX-VNNI/FMA (.NET 10+).
    /// Uses a 128 MiB index in place of the packed shared matrix. Other platforms use the batched path.</summary>
    public static ModelAdapter FilteredAdapter { get; } = new M2M100Adapter(packDecoder: true, batchVocabulary: true, filterVocabulary: true);

    /// <summary>Load a reusable translator. AVX-VNNI/FMA (.NET 10+) enables compact decoder weights and bounded vocabulary search.</summary>
    public static ModelHandle<M2M100TranslationSession> Load(string path, CancellationToken cancellationToken = default)
    {
        // On CPUs without the index, avoid the batched adapter's extra shared matrix.
        var adapter = VocabularyFilter.StorageBytes(M2M100Profile.HiddenSize, M2M100Profile.VocabularySize) != 0
            ? FilteredAdapter : Adapter;
        return ModelHandle<M2M100TranslationSession>.Load(path,
            new() { MaxControlledBytes = 4L << 30, EnableModelReadAhead = true, MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount) },
            new(adapter), model => model.CreateM2M100TranslationSession(), cancellationToken);
    }

    public static string Translate(this ModelHandle<M2M100TranslationSession> translator, string text,
        string sourceLanguage = "en", string targetLanguage = "zh", CancellationToken cancellationToken = default)
        => translator.Session.Run(new(text, sourceLanguage, targetLanguage), cancellationToken).Text;
}

internal sealed class M2M100Adapter(bool packDecoder = false, bool batchVocabulary = false, bool filterVocabulary = false)
    : ModelAdapter<M2M100Profile, M2M100Constants>("maomim2m100", 1024 * 1024, 1)
{
    internal bool FilterVocabulary => filterVocabulary;
    public override string SafetensorsModelType => "m2m_100";

    protected override M2M100Profile? Validate(ModelValidationContext context, CancellationToken cancellationToken) =>
        M2M100Profile.Validate(context, cancellationToken, this, packDecoder, batchVocabulary);

    protected override M2M100Constants BuildConstants(M2M100Profile profile, ModelLoadContext context, CancellationToken cancellationToken) =>
        new(profile, context, cancellationToken);
}
