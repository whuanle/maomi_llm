namespace Maomi.LLM.Runtime.Models.Ocr;

/// <summary>Caller-owned immutable recognition snapshot, independent of session/model lifetime.</summary>
public sealed class OcrRecResult
{
    private OcrRecResult(string text, float confidence, int[] ids, float[] probabilities)
    { Text = text; MeanConfidence = confidence; CharacterIds = Array.AsReadOnly(ids); Probabilities = Array.AsReadOnly(probabilities); }
    public string Text { get; }
    public float MeanConfidence { get; }
    public IReadOnlyList<int> CharacterIds { get; }
    public IReadOnlyList<float> Probabilities { get; }

    /// <summary>Copies caller buffers into an immutable snapshot. Confidence semantics belong to the model family.</summary>
    public static OcrRecResult Create(string text, float confidence, ReadOnlySpan<int> characterIds, ReadOnlySpan<float> probabilities)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (!float.IsFinite(confidence) || confidence is < 0 or > 1) throw new ArgumentOutOfRangeException(nameof(confidence));
        if (characterIds.Length != probabilities.Length) throw new ArgumentException("Character IDs and probabilities must have equal lengths.");
        foreach (int id in characterIds) if (id < 0) throw new ArgumentOutOfRangeException(nameof(characterIds));
        foreach (float probability in probabilities)
            if (!float.IsFinite(probability) || probability is < 0 or > 1) throw new ArgumentOutOfRangeException(nameof(probabilities));
        return new(text, confidence, characterIds.ToArray(), probabilities.ToArray());
    }
}

