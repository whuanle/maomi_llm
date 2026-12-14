namespace Maomi.LLM.Runtime.BM25;

public sealed record Bm25Word(string Text, int Frequency = 1_000_000);

public sealed record Bm25ChineseTokenizerOptions
{
    public bool UseBuiltInDictionary { get; init; } = true;
    public bool IncludeSubwords { get; init; } = true;
    public bool IncludeUnknownBigrams { get; init; } = true;
}
