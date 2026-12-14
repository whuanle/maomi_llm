namespace Maomi.LLM.Runtime.BM25;

/// <summary>
/// A deterministic, thread-safe tokenizer. Its configuration and output must stay immutable for the
/// lifetime of an index. ConfigurationId identifies algorithm, dictionary and normalization revisions.
/// </summary>
public interface IBm25Tokenizer
{
    string ConfigurationId { get; }
    IReadOnlyList<string> Tokenize(string text, CancellationToken cancellationToken = default);
}

/// <summary>Original dictionary-free character/bigram rules, also used for v1 snapshot compatibility.</summary>
public sealed class Bm25RuleTokenizer : IBm25Tokenizer
{
    public string ConfigurationId => "maomi-rule-v1";
    public IReadOnlyList<string> Tokenize(string text, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length > 1_000_000) throw new EngineException(EngineError.InputLimitExceeded, "Tokenizer input exceeds the character limit.");
        cancellationToken.ThrowIfCancellationRequested();
        return Array.AsReadOnly(Bm25Tokenizer.Frequencies(text, cancellationToken)
            .SelectMany(x => Enumerable.Repeat(x.Key, x.Value)).ToArray());
    }
}
