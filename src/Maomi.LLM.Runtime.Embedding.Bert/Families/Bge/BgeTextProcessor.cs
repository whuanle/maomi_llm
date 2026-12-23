using Maomi.LLM.Runtime.Models.Embedding.Bert;

namespace Maomi.LLM.Runtime.Models.Embedding.Bge;

/// <summary>Single-text BGE preparation and CLS pooling for caller-owned tensor buffers.
/// Share the processor across rows and sessions, then dispose after the last use.</summary>
public sealed class BgeTextProcessor : IDisposable
{
    private readonly BertWordPieceTokenizer _tokenizer;
    private readonly BertEmbeddingDefinition _definition;
    private readonly string _queryPrefix;
    private bool _disposed;

    public BgeTextProcessor(string modelId, ReadOnlySpan<byte> vocabulary, CancellationToken cancellationToken = default)
    {
        _definition = BgeEmbeddingRuntime.Definitions.SingleOrDefault(d => d.Id == modelId)
            ?? throw new ArgumentException("Unknown BGE profile.", nameof(modelId));
        _queryPrefix = BgeEmbeddingProgram.QueryPrefix(_definition.Id);
        _tokenizer = BertWordPieceTokenizer.Create(_definition, vocabulary, cancellationToken);
    }

    public int Dimensions => _definition.HiddenSize;

    /// <summary>Fill one row, including CLS, SEP and right padding. Returns the active length.
    /// A row too short for the text is rejected before any caller buffer is modified.</summary>
    public int Prepare(string text, EmbeddingTextRole role, Span<long> inputIds,
        Span<long> attentionMask, Span<long> tokenTypeIds, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(text);
        if (!Enum.IsDefined(role)) throw new ArgumentOutOfRangeException(nameof(role));
        if (inputIds.Length is < 2 or > BertEmbeddingDefinition.MaxTokens ||
            inputIds.Length != attentionMask.Length || inputIds.Length != tokenTypeIds.Length ||
            inputIds.Overlaps(attentionMask) || inputIds.Overlaps(tokenTypeIds) || attentionMask.Overlaps(tokenTypeIds))
            throw new ArgumentException("Expected three distinct rows of the same length in 2..512.");
        cancellationToken.ThrowIfCancellationRequested();
        if (role == EmbeddingTextRole.Query)
        {
            if (text.Length > 65536) throw new EngineException(EngineError.InputLimitExceeded, "BGE text too long.", "text");
            text = string.Concat(_queryPrefix, text);
        }
        Span<int> tokens = stackalloc int[BertEmbeddingDefinition.MaxTokens];
        int count = _tokenizer.Encode(text, tokens, true, out _, cancellationToken);
        if (count > inputIds.Length)
            throw new ArgumentException($"Expected a row of at least {count} tokens.", nameof(inputIds));
        for (int i = 0; i < count; i++) inputIds[i] = tokens[i];
        inputIds[count..].Clear();
        attentionMask[..count].Fill(1);
        attentionMask[count..].Clear();
        tokenTypeIds.Clear();
        return count;
    }

    /// <summary>Normalize the first token of one [sequence, hidden] output, ignoring padding.</summary>
    public void Pool(ReadOnlySpan<float> hidden, Span<float> vector)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (vector.Length != Dimensions || hidden.Length % Dimensions != 0 ||
            hidden.Length / Dimensions is < 2 or > BertEmbeddingDefinition.MaxTokens || hidden.Overlaps(vector))
            throw new ArgumentException("Expected one BGE hidden-state matrix and a distinct vector.");
        var cls = hidden[..Dimensions];
        double sum = 0;
        foreach (float value in cls) sum += (double)value * value;
        if (!double.IsFinite(sum) || sum <= 0) throw new InvalidDataException("Invalid CLS vector.");
        double scale = 1 / Math.Sqrt(sum);
        for (int i = 0; i < vector.Length; i++) vector[i] = (float)(cls[i] * scale);
    }

    public void Dispose()
    {
        _disposed = true;
        _tokenizer.Dispose();
    }
}
