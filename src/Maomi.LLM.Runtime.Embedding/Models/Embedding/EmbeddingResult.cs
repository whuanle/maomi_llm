namespace Maomi.LLM.Runtime.Models.Embedding;
/// <summary>Caller-owned immutable snapshot; valid after later runs and disposal.</summary>
public sealed class EmbeddingResult
{
    public EmbeddingResult(ReadOnlySpan<float> vector, int tokenCount, bool truncated)
    {
        if (vector.IsEmpty) throw new ArgumentException("The embedding vector must not be empty.", nameof(vector));
        if (tokenCount < 0) throw new ArgumentOutOfRangeException(nameof(tokenCount));
        foreach (float value in vector)
            if (!float.IsFinite(value)) throw new ArgumentException("The embedding vector must contain only finite values.", nameof(vector));
        Vector = Array.AsReadOnly(vector.ToArray());
        TokenCount = tokenCount;
        Truncated = truncated;
    }
    public IReadOnlyList<float> Vector { get; }
    public int TokenCount { get; }
    public bool Truncated { get; }
}
