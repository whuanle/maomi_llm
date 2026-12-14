namespace Maomi.LLM.Runtime.BM25;

public sealed record Bm25MultilingualTokenizerOptions
{
    public bool StemEnglish { get; init; } = true;
    public bool SplitIdentifiers { get; init; } = true;
    public bool UseBuiltInTechnicalTerms { get; init; } = true;
    public Bm25ChineseTokenizerOptions Chinese { get; init; } = new();
}

/// <summary>A canonical domain term and explicit aliases; strings may contain spaces and scripts.</summary>
public sealed class Bm25Term
{
    public string Canonical { get; }
    public IReadOnlyList<string> Aliases { get; }
    public Bm25Term(string canonical, params string[] aliases)
    {
        ArgumentNullException.ThrowIfNull(canonical);
        ArgumentNullException.ThrowIfNull(aliases);
        Canonical = canonical;
        Aliases = Array.AsReadOnly((string[])aliases.Clone());
    }
}
