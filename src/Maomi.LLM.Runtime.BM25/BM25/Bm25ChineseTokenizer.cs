using System.Collections.Frozen;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;

namespace Maomi.LLM.Runtime.BM25;

/// <summary>Immutable dictionary-frequency segmentation; no HMM, model calls or network access.</summary>
public sealed class Bm25ChineseTokenizer : IBm25Tokenizer
{
    public static Bm25ChineseTokenizer Default { get; } = new();
    internal const int MaxUserWords = 10_000;
    private readonly FrozenDictionary<string, int> _user;
    private readonly FrozenSet<string> _stops;
    private readonly Lazy<LexicalStats> _stats;
    public string ConfigurationId { get; }
    public Bm25ChineseTokenizerOptions Options { get; }
    public IReadOnlyList<Bm25Word> UserWords { get; }
    public IReadOnlyList<string> StopWords { get; }
    public int DictionaryEntryCount => _stats.Value.Count;
    public string? BuiltInDictionarySha256 => Options.UseBuiltInDictionary ? Bm25ChineseDictionary.Sha256 : null;

    public Bm25ChineseTokenizer(IEnumerable<Bm25Word>? userWords = null, IEnumerable<string>? stopWords = null,
        Bm25ChineseTokenizerOptions? options = null)
    {
        Options = options ?? new();
        var words = new Dictionary<string, int>(StringComparer.Ordinal);
        int count = 0;
        foreach (Bm25Word word in userWords ?? Array.Empty<Bm25Word>())
        {
            if (++count > MaxUserWords) throw new EngineException(EngineError.InputLimitExceeded, "Too many BM25 user words.");
            ArgumentNullException.ThrowIfNull(word);
            if (word.Frequency <= 0) throw new ArgumentOutOfRangeException(nameof(userWords), "Word frequency must be positive.");
            string term = NormalizeTerm(word.Text);
            if (!words.TryAdd(term, word.Frequency)) throw new ArgumentException("Duplicate normalized BM25 user word.", nameof(userWords));
        }
        _user = words.ToFrozenDictionary(StringComparer.Ordinal);
        var stops = new HashSet<string>(StringComparer.Ordinal);
        count = 0;
        foreach (string stop in stopWords ?? Array.Empty<string>())
        {
            if (++count > MaxUserWords) throw new EngineException(EngineError.InputLimitExceeded, "Too many BM25 stopwords.");
            stops.Add(NormalizeTerm(stop));
        }
        _stops = stops.ToFrozenSet(StringComparer.Ordinal);
        UserWords = Array.AsReadOnly(words.OrderBy(x => x.Key, StringComparer.Ordinal).Select(x => new Bm25Word(x.Key, x.Value)).ToArray());
        StopWords = Array.AsReadOnly(stops.Order(StringComparer.Ordinal).ToArray());
        _stats = new(BuildStats);
        ConfigurationId = ComputeId();
    }

    /// <summary>Read lines: word [positive-frequency] [optional-POS]. Leaves reader open.</summary>
    public static Bm25ChineseTokenizer FromUserDictionary(TextReader reader, IEnumerable<string>? stopWords = null,
        Bm25ChineseTokenizerOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(reader);
        var words = new List<Bm25Word>();
        var line = new StringBuilder();
        int total = 0;
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int value = reader.Read();
            if (value >= 0 && ++total > 1_000_000)
                throw new EngineException(EngineError.InputLimitExceeded, "BM25 dictionary text limit exceeded.");
            if (value < 0 || value == '\n')
            {
                string record = line.ToString().Trim().TrimStart('\uFEFF');
                line.Clear();
                if (record.Length != 0 && !record.StartsWith('#'))
                {
                    string[] fields = record.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
                    int frequency = 1_000_000;
                    if (fields.Length is < 1 or > 3 || (fields.Length >= 2 &&
                        (!int.TryParse(fields[1], NumberStyles.None, CultureInfo.InvariantCulture, out frequency) || frequency <= 0)))
                        throw new InvalidDataException("Expected word [positive-frequency] [POS].");
                    if (words.Count >= MaxUserWords) throw new EngineException(EngineError.InputLimitExceeded, "Too many BM25 user words.");
                    words.Add(new(fields[0], frequency));
                }
                if (value < 0) break;
            }
            else
            {
                if (line.Length >= 1024)
                    throw new EngineException(EngineError.InputLimitExceeded, "BM25 dictionary text/line limit exceeded.");
                line.Append((char)value);
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
        return new(words, stopWords, options);
    }

    public IReadOnlyList<string> Tokenize(string text, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(text);
        if (text.Length > 1_000_000) throw new EngineException(EngineError.InputLimitExceeded, "Tokenizer input exceeds the character limit.");
        cancellationToken.ThrowIfCancellationRequested();
        string normalized = text.Normalize(NormalizationForm.FormKC).ToLowerInvariant();
        if (normalized.Length > 4_000_000) throw new EngineException(EngineError.InputLimitExceeded, "Normalized tokenizer input exceeds the character limit.");
        var result = new List<string>();
        for (int position = 0; position < normalized.Length;)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Rune rune = Rune.GetRuneAt(normalized, position);
            if (!IsLexical(rune)) { position += rune.Utf16SequenceLength; continue; }
            int start = position;
            do
            {
                position += rune.Utf16SequenceLength;
                if (position == normalized.Length) break;
                rune = Rune.GetRuneAt(normalized, position);
            } while (IsLexical(rune));
            Segment(normalized[start..position], result, cancellationToken);
        }
        cancellationToken.ThrowIfCancellationRequested();
        return Array.AsReadOnly(result.ToArray());
    }

    private void Segment(string run, List<string> output, CancellationToken ct)
    {
        // Single western words require no dictionary traversal (but business overrides may span scripts).
        if (_user.Count == 0 && run.EnumerateRunes().All(x => IsWestern(x) && Rune.IsLetterOrDigit(x)))
        { Emit(run); return; }
        LexicalStats stats = _stats.Value;
        double logTotal = Math.Log(Math.Max(1, stats.Total));
        var scores = new double[run.Length + 1];
        var next = new int[run.Length + 1];
        var westernEnds = new int[run.Length + 1];
        for (int i = run.Length - 1; i >= 0; i--)
        {
            if (char.IsLowSurrogate(run[i])) continue;
            if ((i & 127) == 0) ct.ThrowIfCancellationRequested();
            Rune rune = Rune.GetRuneAt(run, i);
            int scalarEnd = i + rune.Utf16SequenceLength;
            bool western = IsWestern(rune);
            westernEnds[i] = western && scalarEnd < run.Length && IsWestern(Rune.GetRuneAt(run, scalarEnd))
                ? westernEnds[scalarEnd] : scalarEnd;
            bool lexical = Rune.IsLetterOrDigit(rune);
            int bestEnd = western && lexical ? westernEnds[i] : scalarEnd;
            double best = scores[bestEnd] - (lexical ? logTotal : 0);
            int maximum = Math.Min(run.Length, i + stats.MaxChars);
            for (int end = scalarEnd; end <= maximum; end++)
            {
                if (end < run.Length && char.IsLowSurrogate(run[end])) continue;
                if (!TryFrequency(run.AsSpan(i, end - i), out int frequency)) continue;
                double score = Math.Log(frequency) - logTotal + scores[end];
                if (score > best || (score == best && end > bestEnd)) { best = score; bestEnd = end; }
            }
            scores[i] = best; next[i] = bestEnd;
        }
        string? previousSingle = null;
        for (int i = 0; i < run.Length;)
        {
            ct.ThrowIfCancellationRequested();
            int end = next[i];
            string token = run[i..end];
            Rune first = Rune.GetRuneAt(token, 0);
            if (Rune.IsLetterOrDigit(first) || TryFrequency(token.AsSpan(), out _))
            {
                Emit(token);
                bool singleCjk = IsCjk(first.Value) && token.Length == first.Utf16SequenceLength && !_stops.Contains(token);
                if (Options.IncludeUnknownBigrams && singleCjk && previousSingle is not null) Emit(previousSingle + token);
                previousSingle = singleCjk ? token : null;
                if (Options.IncludeSubwords && !_stops.Contains(token)) AddSubwords(token);
            }
            else previousSingle = null;
            i = end;
        }

        void Emit(string token)
        {
            if (_stops.Contains(token)) return;
            if (output.Count >= 2_000_000) throw new EngineException(EngineError.InputLimitExceeded, "Tokenizer term limit exceeded.");
            output.Add(token);
        }

        void AddSubwords(string token)
        {
            for (int start = 0; start < token.Length;)
            {
                int end = start;
                for (int size = 1; size <= 3 && end < token.Length; size++)
                {
                    end += Rune.GetRuneAt(token, end).Utf16SequenceLength;
                    if (size >= 2 && end - start < token.Length && TryFrequency(token.AsSpan(start, end - start), out _))
                        Emit(token[start..end]);
                }
                start += Rune.GetRuneAt(token, start).Utf16SequenceLength;
            }
        }
    }

    private bool TryFrequency(ReadOnlySpan<char> word, out int frequency)
    {
#if NET8_0
        string key = word.ToString();
        if (_user.TryGetValue(key, out frequency)) return true;
        if (Options.UseBuiltInDictionary)
            return Bm25ChineseDictionary.BuiltIn.Value.Words.TryGetValue(key, out frequency);
#else
        if (_user.GetAlternateLookup<ReadOnlySpan<char>>().TryGetValue(word, out frequency)) return true;
        if (Options.UseBuiltInDictionary)
            return Bm25ChineseDictionary.BuiltIn.Value.Words.GetAlternateLookup<ReadOnlySpan<char>>().TryGetValue(word, out frequency);
#endif
        frequency = 0; return false;
    }

    private LexicalStats BuildStats()
    {
        var dictionary = Options.UseBuiltInDictionary ? Bm25ChineseDictionary.BuiltIn.Value : null;
        long total = dictionary?.TotalFrequency ?? 0;
        int count = dictionary?.Words.Count ?? 0;
        int max = dictionary?.MaxWordChars ?? 1;
        foreach (var (word, frequency) in _user)
        {
            if (dictionary is not null && dictionary.Words.TryGetValue(word, out int original)) total -= original;
            else count++;
            total += frequency; max = Math.Max(max, word.Length);
        }
        return new(total, max, count);
    }

    private string ComputeId()
    {
        using var data = new MemoryStream();
        using (var writer = new BinaryWriter(data, Encoding.UTF8, leaveOpen: true))
        {
            writer.Write("maomi-zh-dag-v1"); writer.Write(BuiltInDictionarySha256 ?? "none");
            writer.Write(Options.IncludeSubwords); writer.Write(Options.IncludeUnknownBigrams);
            writer.Write(UserWords.Count);
            foreach (var word in UserWords) { writer.Write(word.Text); writer.Write(word.Frequency); }
            writer.Write(StopWords.Count);
            foreach (string stop in StopWords) writer.Write(stop);
        }
        return "maomi-zh-dag-v1:" + Convert.ToHexStringLower(SHA256.HashData(data.GetBuffer().AsSpan(0, checked((int)data.Length))));
    }

    private static string NormalizeTerm(string text)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(text);
        if (text.Length > 64) throw new ArgumentException("Dictionary words must fit 64 UTF-16 units.", nameof(text));
        string word = text.Normalize(NormalizationForm.FormKC).ToLowerInvariant();
        if (word.Length > 64 || !word.EnumerateRunes().All(IsLexical) || !word.EnumerateRunes().Any(Rune.IsLetterOrDigit))
            throw new ArgumentException("Dictionary words must be lexical terms of at most 64 UTF-16 units.", nameof(text));
        return word;
    }

    private static bool IsLexical(Rune rune) => Rune.IsLetterOrDigit(rune) ||
        Rune.GetUnicodeCategory(rune) is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark ||
        rune.Value is '#' or '+' or '&' or '_' or '-' or '.';
    private static bool IsWestern(Rune rune) => !IsCjk(rune.Value) && (Rune.IsLetterOrDigit(rune) ||
        Rune.GetUnicodeCategory(rune) is UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark);
    private static bool IsCjk(int value) => value is >= 0x3400 and <= 0x4DBF or >= 0x4E00 and <= 0x9FFF or
        >= 0xF900 and <= 0xFAFF or >= 0x20000 and <= 0x323AF or >= 0x3040 and <= 0x30FF or >= 0xAC00 and <= 0xD7AF;
    private sealed record LexicalStats(long Total, int MaxChars, int Count);
}
