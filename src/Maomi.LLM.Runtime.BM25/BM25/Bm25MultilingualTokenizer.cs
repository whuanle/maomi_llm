using System.Collections.Frozen;
using System.Security.Cryptography;
using System.Text;

namespace Maomi.LLM.Runtime.BM25;

/// <summary>Chinese frequency segmentation, English/identifier analysis and explicit domain aliases.</summary>
public sealed partial class Bm25MultilingualTokenizer : IBm25Tokenizer
{
    private static readonly Lazy<Glossary> BuiltIn = new(LoadGlossary);
    public static Bm25MultilingualTokenizer Default { get; } = new();
    private readonly Bm25TermMatcher _matcher;
    private readonly FrozenSet<string> _stops;
    private readonly FrozenSet<string> _protected;
    internal Bm25ChineseTokenizer ChineseTokenizer { get; }
    public Bm25MultilingualTokenizerOptions Options { get; }
    public IReadOnlyList<Bm25Word> UserWords => ChineseTokenizer.UserWords;
    public IReadOnlyList<Bm25Term> Terms { get; }
    public IReadOnlyList<string> StopWords { get; }
    public string ConfigurationId { get; }
    public string? BuiltInTechnicalTermsSha256 => Options.UseBuiltInTechnicalTerms ? BuiltIn.Value.Hash : null;

    public Bm25MultilingualTokenizer(IEnumerable<Bm25Word>? userWords = null, IEnumerable<Bm25Term>? terms = null,
        IEnumerable<string>? stopWords = null, Bm25MultilingualTokenizerOptions? options = null)
    {
        Options = options ?? new();
        if (Options.Chinese is null) throw new ArgumentException("Chinese tokenizer options are required.", nameof(options));
        var stops = new HashSet<string>(StringComparer.Ordinal);
        int stopCount = 0;
        foreach (string word in stopWords ?? Array.Empty<string>())
        {
            if (++stopCount > 10_000) throw new EngineException(EngineError.InputLimitExceeded, "Too many multilingual stopwords.");
            stops.Add(Bm25TermMatcher.Normalize(word, 64, false));
        }
        _stops = stops.ToFrozenSet(StringComparer.Ordinal);
        StopWords = Array.AsReadOnly(stops.Order(StringComparer.Ordinal).ToArray());
        // English stopwords are applied below; the Chinese analyzer only needs pure CJK stopwords.
        ChineseTokenizer = new(userWords, stops.Where(x => x.EnumerateRunes().All(r => Bm25TermMatcher.IsCjk(r.Value))), Options.Chinese);
        _protected = UserWords.Select(x => x.Text).ToFrozenSet(StringComparer.Ordinal);
        Terms = NormalizeTerms(terms ?? Array.Empty<Bm25Term>());
        var combined = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        foreach (Bm25Term term in (Options.UseBuiltInTechnicalTerms ? BuiltIn.Value.Terms : Array.Empty<Bm25Term>()).Concat(Terms))
        {
            if (!combined.TryGetValue(term.Canonical, out var aliases)) combined.Add(term.Canonical, aliases = new(StringComparer.Ordinal));
            foreach (string alias in term.Aliases) aliases.Add(alias);
        }
        _matcher = new(combined.OrderBy(x => x.Key, StringComparer.Ordinal)
            .Select(x => new Bm25Term(x.Key, x.Value.Order(StringComparer.Ordinal).ToArray())));
        ConfigurationId = ComputeId();
    }

    public IReadOnlyList<string> Tokenize(string text, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length > 1_000_000) throw new EngineException(EngineError.InputLimitExceeded, "Tokenizer input exceeds the character limit.");
        cancellationToken.ThrowIfCancellationRequested();
        string normalized = Bm25TermMatcher.NormalizeText(text);
        if (normalized.Length > 4_000_000) throw new EngineException(EngineError.InputLimitExceeded, "Normalized tokenizer input exceeds the character limit.");
        string lower = normalized.ToLowerInvariant();
        var output = new List<string>();
        var concepts = new HashSet<string>(StringComparer.Ordinal);
        if (lower.EnumerateRunes().Any(r => Bm25TermMatcher.IsCjk(r.Value)))
        {
            foreach (string token in ChineseTokenizer.Tokenize(normalized, cancellationToken))
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (token.EnumerateRunes().Any(r => Bm25TermMatcher.IsCjk(r.Value))) Emit(token);
            }
        }
        for (int position = 0; position < normalized.Length;)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Rune rune = Rune.GetRuneAt(normalized, position);
            if (!Bm25TermMatcher.Western(rune)) { position += rune.Utf16SequenceLength; continue; }
            int start = position;
            do
            {
                position += rune.Utf16SequenceLength;
                if (position == normalized.Length) break;
                rune = Rune.GetRuneAt(normalized, position);
            } while (Bm25TermMatcher.Western(rune));
            string raw = normalized[start..position].Trim('\'', '-', '_', '/', '&');
            raw = raw.TrimEnd('.');
            if (raw.EndsWith("'s", StringComparison.OrdinalIgnoreCase)) raw = raw[..^2];
            if (raw.Length == 0 || !raw.EnumerateRunes().Any(Rune.IsLetterOrDigit)) continue;
            AddWestern(raw);
        }
        _matcher.AddMatches(lower, Emit, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        return Array.AsReadOnly(output.ToArray());

        void Emit(string token)
        {
            if (_stops.Contains(token)) return;
            if (token.StartsWith("@term:", StringComparison.Ordinal) && _stops.Contains(token[6..])) return;
            // Concept tags express presence per analyzed chunk/query, avoiding alias/component double-counting.
            if (token.StartsWith("@term:", StringComparison.Ordinal) && !concepts.Add(token)) return;
            if (output.Count >= 2_000_000) throw new EngineException(EngineError.InputLimitExceeded, "Tokenizer term limit exceeded.");
            output.Add(token);
        }

        void AddWestern(string raw)
        {
            var seen = new HashSet<string>(StringComparer.Ordinal);
            AddWord(raw.ToLowerInvariant());
            if (!Options.SplitIdentifiers || raw.EndsWith('+') || raw.EndsWith('#') || raw.StartsWith('.')) return;
            bool splitCamel = !_matcher.IsLiteral(raw.ToLowerInvariant()) && !_protected.Contains(raw.ToLowerInvariant());
            int start = 0;
            for (int i = 0; i <= raw.Length; i++)
            {
                bool separator = i == raw.Length || raw[i] is '_' or '-' or '.' or '/' or '&';
                bool camel = splitCamel && i > start && i < raw.Length && char.IsUpper(raw[i]) &&
                    (char.IsLower(raw[i - 1]) || (char.IsUpper(raw[i - 1]) && i + 1 < raw.Length && char.IsLower(raw[i + 1])));
                if (!separator && !camel) continue;
                if (i > start) AddWord(raw[start..i].ToLowerInvariant());
                start = separator ? i + 1 : i;
            }

            void AddWord(string word)
            {
                if (word.Length == 0 || _stops.Contains(word) || !seen.Add(word)) return;
                Emit(word);
                _matcher.AddMatches(word, Emit, cancellationToken);
                if (!Options.StemEnglish || word.Length is < 2 or > 64 || _matcher.IsLiteral(word) || _protected.Contains(word) ||
                    !word.All(c => c is >= 'a' and <= 'z')) return;
                string lemma = word switch
                {
                    "children" => "child", "men" => "man", "women" => "woman", "teeth" => "tooth", "feet" => "foot",
                    "mice" => "mouse", "geese" => "goose", "went" or "gone" => "go", "indices" => "index",
                    "matrices" => "matrix", "vertices" => "vertex", "analyses" => "analysis", "diagnoses" => "diagnosis",
                    _ => word
                };
                string stem = "@stem:" + Bm25EnglishStemmer.Stem(lemma);
                if (seen.Add(stem)) Emit(stem);
            }
        }
    }

    internal static IReadOnlyList<Bm25Term> NormalizeTerms(IEnumerable<Bm25Term> terms)
    {
        var output = new Dictionary<string, Bm25Term>(StringComparer.Ordinal);
        int count = 0, aliases = 0, chars = 0;
        foreach (Bm25Term term in terms)
        {
            if (++count > Bm25TermMatcher.MaxTerms) throw new EngineException(EngineError.InputLimitExceeded, "Too many domain terms.");
            ArgumentNullException.ThrowIfNull(term);
            string canonical = Bm25TermMatcher.Normalize(term.Canonical, 64, true);
            if (term.Aliases.Count > 32) throw new EngineException(EngineError.InputLimitExceeded, "Too many aliases per term.");
            var normalized = new HashSet<string>(StringComparer.Ordinal);
            foreach (string alias in term.Aliases.Prepend(canonical))
            {
                string value = Bm25TermMatcher.Normalize(alias, 128, true);
                if (++aliases > Bm25TermMatcher.MaxAliases || (long)chars + value.Length > 1_000_000)
                    throw new EngineException(EngineError.InputLimitExceeded, "Alias count/character limit exceeded.");
                chars += value.Length;
                if (value != canonical) normalized.Add(value);
            }
            if (!output.TryAdd(canonical, new(canonical, normalized.Order(StringComparer.Ordinal).ToArray())))
                throw new ArgumentException("Duplicate normalized canonical term.", nameof(terms));
        }
        return Array.AsReadOnly(output.Values.OrderBy(x => x.Canonical, StringComparer.Ordinal).ToArray());
    }

    private string ComputeId()
    {
        using var bytes = new MemoryStream();
        using (var writer = new BinaryWriter(bytes, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write("maomi-multilingual-v1"); writer.Write(ChineseTokenizer.ConfigurationId);
            writer.Write(BuiltInTechnicalTermsSha256 ?? "none");
            writer.Write(Options.StemEnglish); writer.Write(Options.SplitIdentifiers);
            writer.Write(Terms.Count);
            foreach (Bm25Term term in Terms)
            { writer.Write(term.Canonical); writer.Write(term.Aliases.Count); foreach (string alias in term.Aliases) writer.Write(alias); }
            writer.Write(StopWords.Count); foreach (string stop in StopWords) writer.Write(stop);
        }
        return "maomi-multilingual-v1:" + Convert.ToHexStringLower(SHA256.HashData(bytes.GetBuffer().AsSpan(0, checked((int)bytes.Length))));
    }

    private static Glossary LoadGlossary()
    {
        using Stream stream = typeof(Bm25MultilingualTokenizer).Assembly.GetManifestResourceStream("Maomi.LLM.Runtime.BM25.technical-terms.tsv")
            ?? throw new InvalidDataException("Built-in technical glossary is missing.");
        string hash = Convert.ToHexStringLower(SHA256.HashData(stream)); stream.Position = 0;
        using var reader = new StreamReader(stream, new UTF8Encoding(false, true));
        var definitions = new List<Bm25Term>();
        while (reader.ReadLine() is string line)
        { if (line.Length == 0 || line.StartsWith('#')) continue; string[] fields = line.Split('\t'); definitions.Add(new(fields[0], fields[1..])); }
        return new(hash, NormalizeTerms(definitions));
    }
    private sealed record Glossary(string Hash, IReadOnlyList<Bm25Term> Terms);
}
