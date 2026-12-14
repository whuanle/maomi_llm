namespace Maomi.LLM.Runtime.Models.Embedding.Bert;

public enum BertEmbeddingPooling { Mean, Cls }
public enum EmbeddingTextRole { Raw, Query, Passage }

/// <summary>Family-owned frozen source contract, not a model-file supplied executable definition.</summary>
public sealed record BertEmbeddingDefinition(string Id, string Family, string Repository, string Revision,
    int HiddenSize, int IntermediateSize, int Layers, int Heads, int VocabularySize,
    string ConfigSha256, string TokenizerSha256, string VocabularySha256, string SourceWeightSha256,
    string WeightDtype, BertEmbeddingPooling Pooling, bool LowerCase = true, bool StripAccents = true,
    float LayerNormEpsilon = 1e-12f)
{
    public const int MaxTokens = 512;
    internal void Validate()
    {
        if (HiddenSize is < 32 or > 512 || HiddenSize % 32 != 0 || IntermediateSize != HiddenSize * 4 ||
            Layers is < 1 or > 24 || Heads < 1 || HiddenSize % Heads != 0 || VocabularySize is < 104 or > 65536 ||
            WeightDtype is not ("F32" or "F16") || !Enum.IsDefined(Pooling) ||
            LayerNormEpsilon != 1e-12f || string.IsNullOrWhiteSpace(Id) || string.IsNullOrWhiteSpace(Family))
            throw new ArgumentException("Unsupported bounded BERT definition.");
        foreach (string hash in new[] { ConfigSha256, TokenizerSha256, VocabularySha256, SourceWeightSha256 })
            if (hash.Length != 64 || !hash.All(Uri.IsHexDigit)) throw new ArgumentException("Expected SHA256 identity.");
    }
}

public sealed record BertEmbeddingOptions
{
    /// <summary>Maximum workers for one encoder, including the caller. Set to one for serial execution.</summary>
    public int MaxProjectionThreads { get; init; } = 4;
    public bool RejectTruncation { get; init; }
    public EmbeddingTextRole Role { get; init; } = EmbeddingTextRole.Raw;
}

/// <summary>Optional synchronous diagnostic observer. Spans expire on callback return.
/// Callbacks execute under the task CPU permit and must cooperate with cancellation and never join their own task.</summary>
public interface IBertEmbeddingObserver
{
    void Tokens(ReadOnlySpan<int> ids, bool truncated);
    void Hidden(int layer, ReadOnlySpan<float> values, int tokens, int width);
}
