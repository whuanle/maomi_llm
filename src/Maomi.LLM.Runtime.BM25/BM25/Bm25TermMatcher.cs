using System.Collections.Frozen;
using System.Globalization;
using System.Text;

namespace Maomi.LLM.Runtime.BM25;

internal sealed class Bm25TermMatcher
{
    internal const int MaxTerms = 10_000;
    internal const int MaxAliases = 20_000;
    private readonly Node _root = new();
    private readonly FrozenSet<string> _literals;

    internal Bm25TermMatcher(IEnumerable<Bm25Term> terms)
    {
        var aliases = new Dictionary<string, string>(StringComparer.Ordinal);
        int chars = 0;
        foreach (Bm25Term term in terms)
        foreach (string alias in term.Aliases.Prepend(term.Canonical))
        {
            if (aliases.TryGetValue(alias, out string? existing))
            {
                if (existing != term.Canonical) throw new ArgumentException($"Ambiguous term alias: {alias}", nameof(terms));
                continue;
            }
            if (aliases.Count >= MaxAliases || (long)chars + alias.Length > 1_000_000)
                throw new EngineException(EngineError.InputLimitExceeded, "Technical alias count/character limit exceeded.");
            aliases.Add(alias, term.Canonical); chars += alias.Length;
            Node node = _root;
            foreach (char c in alias)
            {
                if (!node.Children.TryGetValue(c, out Node? child)) node.Children.Add(c, child = new());
                node = child;
            }
            node.Canonical = term.Canonical;
        }
        _literals = aliases.Keys.Where(x => !x.Contains(' ')).ToFrozenSet(StringComparer.Ordinal);
    }

    internal bool IsLiteral(string word) => _literals.Contains(word);

    internal void AddMatches(string text, Action<string> emit, CancellationToken ct)
    {
        for (int start = 0; start < text.Length;)
        {
            if ((start & 255) == 0) ct.ThrowIfCancellationRequested();
            Node node = _root;
            string? canonical = null; int matchedEnd = start;
            if (Boundary(text, start))
            {
                for (int end = start; end < text.Length && end - start < 128; end++)
                {
                    if (!node.Children.TryGetValue(text[end], out Node? child)) break;
                    node = child;
                    if (node.Canonical is not null && Boundary(text, end + 1))
                    { canonical = node.Canonical; matchedEnd = end + 1; }
                }
            }
            if (canonical is not null) { emit("@term:" + canonical); start = matchedEnd; }
            else start += Rune.GetRuneAt(text, start).Utf16SequenceLength;
        }
    }

    internal static string Normalize(string text, int maxChars, bool phrase)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        if (text.Length > maxChars) throw new ArgumentException("Term exceeds the character limit.", nameof(text));
        string canonical = NormalizeText(text).Trim().ToLowerInvariant();
        if (canonical.Length == 0 || canonical.Length > maxChars || (!phrase && canonical.Contains(' ')) ||
            !canonical.EnumerateRunes().Any(Rune.IsLetterOrDigit) || canonical.Any(char.IsControl))
            throw new ArgumentException("Invalid technical term or stopword.", nameof(text));
        return canonical;
    }

    internal static string NormalizeText(string text)
    {
        string normalized = text.Normalize(NormalizationForm.FormKC);
        var output = new StringBuilder(normalized.Length);
        bool space = false;
        foreach (Rune rune in normalized.EnumerateRunes())
        {
            if (Rune.IsWhiteSpace(rune)) { if (!space) output.Append(' '); space = true; }
            else
            {
                output.Append(rune.Value switch { 0x2018 or 0x2019 => "'", 0x2010 or 0x2011 or 0x2212 => "-", _ => rune.ToString() });
                space = false;
            }
        }
        return output.ToString();
    }

    internal static bool IsCjk(int value) => value is >= 0x3400 and <= 0x4DBF or >= 0x4E00 and <= 0x9FFF or
        >= 0xF900 and <= 0xFAFF or >= 0x20000 and <= 0x323AF or >= 0x3040 and <= 0x30FF or >= 0xAC00 and <= 0xD7AF;

    internal static bool Western(Rune rune) => !IsCjk(rune.Value) && (Rune.IsLetterOrDigit(rune) ||
        Rune.GetUnicodeCategory(rune) is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark ||
        rune.Value is '#' or '+' or '&' or '_' or '-' or '.' or '/' or '\'');

    private static bool Boundary(string text, int position)
    {
        if (position == 0 || position == text.Length) return true;
        if (char.IsLowSurrogate(text[position])) return false;
        int previous = position - 1;
        if (char.IsLowSurrogate(text[previous])) previous--;
        Rune left = Rune.GetRuneAt(text, previous), right = Rune.GetRuneAt(text, position);
        if (!Western(left) || !Western(right)) return true;
        // Sentence punctuation after a phrase is a boundary; C#/C++ suffixes stay part of the term.
        if (right.Value is '.' or '-' or '_' or '/' or '&')
        {
            int after = position + right.Utf16SequenceLength;
            if (after == text.Length || !Rune.IsLetterOrDigit(Rune.GetRuneAt(text, after))) return true;
        }
        if (right.Value == '\'')
        {
            int after = position + 1;
            if (after == text.Length || !Western(Rune.GetRuneAt(text, after))) return true;
            if (text[after] == 's' && (after + 1 == text.Length || !Western(Rune.GetRuneAt(text, after + 1)))) return true;
        }
        return false;
    }
    private sealed class Node
    {
        internal Dictionary<char, Node> Children { get; } = new();
        internal string? Canonical { get; set; }
    }
}
