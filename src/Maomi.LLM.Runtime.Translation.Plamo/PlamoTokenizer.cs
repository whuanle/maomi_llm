using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

/// <summary>Scalar based reverse unigram DP and the pinned inherited slow decoder.</summary>
internal sealed class PlamoTokenizer
{
    private const int Boundary = 0xee00;
    private static ReadOnlySpan<int> AddedTokenIds => [0, 1, 2, 3, 16];
    private static readonly UTF8Encoding StrictUtf8 = new(false, true);
    private readonly string[] _tokens = new string[PlamoProfile.VocabularySize];
    private readonly int[] _costs = new int[PlamoProfile.VocabularySize];
    private readonly int[] _bytes = new int[256];
    private readonly int[] _byteValues = Enumerable.Repeat(-1, PlamoProfile.VocabularySize).ToArray();
    private readonly Dictionary<(int Node, int Scalar), int> _edges = new();
    private readonly List<int> _terminal = [-1];
    private readonly Dictionary<string, string> _languages = new(StringComparer.Ordinal);
    internal IReadOnlyDictionary<string, string> Languages => _languages;
    internal static bool IsPythonWhitespace(int scalar) => scalar is >= 9 and <= 13 or >= 28 and <= 32 or 133 or 160 or 5760 or >= 8192 and <= 8202 or 8232 or 8233 or 8239 or 8287 or 12288;

    internal PlamoTokenizer(byte[] vocab, byte[]? costs, byte[] prompt, CancellationToken ct)
    {
        if (costs is not null && costs.Length != _costs.Length * 4) throw PlamoProfile.SchemaError("costs", "Wrong unigram cost count.");
        var seen = new HashSet<string>(StringComparer.Ordinal);
        int id = 0, unknown = 0, control = 0, normal = 0, bytes = 0;
        using var reader = new StringReader(StrictUtf8.GetString(vocab));
        string? line;
        while ((line = reader.ReadLine()) is not null)
        {
            ct.ThrowIfCancellationRequested();
            if (id >= _tokens.Length) throw PlamoProfile.SchemaError("vocab", "Too many vocabulary rows.");
            using var doc = JsonDocument.Parse(line);
            var row = doc.RootElement;
            if (row.GetArrayLength() != 3) throw PlamoProfile.SchemaError("vocab", "Invalid vocabulary row.");
            string token = row[0].GetString()!;
            double score = row[1].GetDouble();
            int[] scalars = Scalars(token);
            if (token.Length == 0 || !seen.Add(token) || scalars.Contains(Boundary) || scalars.Length > 32 || StrictUtf8.GetByteCount(token) > 48 || !double.IsFinite(score))
                throw PlamoProfile.SchemaError("vocab", "Invalid vocabulary spelling or score.");
            int cost = checked((int)Math.Round(score * 10000, MidpointRounding.ToEven));
            if (costs is not null && BinaryPrimitives.ReadInt32LittleEndian(costs.AsSpan(id * 4, 4)) != cost) throw PlamoProfile.SchemaError("costs", "Exported cost disagrees with finite rounded score.");
            _tokens[id] = token; _costs[id] = cost;
            string type = row[2].GetString()!;
            if (type == "BYTE")
            {
                if (token.Length != 6 || !token.StartsWith("<0x", StringComparison.Ordinal) || token[5] != '>') throw PlamoProfile.SchemaError("vocab", "Invalid byte token.");
                int value = Convert.ToInt32(token.Substring(3, 2), 16);
                if (_bytes[value] != 0) throw PlamoProfile.SchemaError("vocab", "Duplicate byte token.");
                _bytes[value] = id; _byteValues[id] = value; bytes++;
            }
            else
            {
                if (token.StartsWith("<0x", StringComparison.Ordinal)) throw PlamoProfile.SchemaError("vocab", "Non-byte token has reserved byte prefix.");
                switch (type) { case "UNKNOWN": unknown++; break; case "CONTROL": control++; break; case "NORMAL": normal++; break; default: throw PlamoProfile.SchemaError("vocab", "Unsupported token type."); }
                int node = 0;
                foreach (int scalar in scalars)
                {
                    if (!_edges.TryGetValue((node, scalar), out int next)) { next = _terminal.Count; _terminal.Add(-1); _edges.Add((node, scalar), next); }
                    node = next;
                }
                _terminal[node] = id;
            }
            id++;
        }
        if (id != _tokens.Length || unknown != 1 || control != 58 || normal != 107205 || bytes != 256 || _bytes.Any(x => x == 0)) throw PlamoProfile.SchemaError("vocab", "Exact vocabulary inventory mismatch.");
        using var profile = JsonDocument.Parse(prompt);
        foreach (var language in profile.RootElement.GetProperty("publishedLanguages").EnumerateObject()) _languages.Add(language.Name, language.Value.GetString()!);
        if (_languages.Count != 53) throw PlamoProfile.SchemaError("languages", "Expected 53 published languages.");
        ct.ThrowIfCancellationRequested();
    }

    internal string Token(int id) { ArgumentOutOfRangeException.ThrowIfNegative(id); ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(id, _tokens.Length); return _tokens[id]; }
    internal string Normalize(string text) { _ = Scalars(text); return text; }
    internal static int[] Scalars(string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        // EnumerateRunes substitutes invalid UTF-16; strict encoding must reject it first.
        _ = StrictUtf8.GetByteCount(text);
        return text.EnumerateRunes().Select(r => r.Value).ToArray();
    }

    internal int[] Encode(string text, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        if (StrictUtf8.GetByteCount(text) > PlamoProfile.MaximumNormalizedBytes) throw new ArgumentException("Identity source exceeds defensive codec bound.", nameof(text));
        var result = new List<int>();
        int start = 0;
        // HF's added-token trie splits before the source Aho preprocessing.
        for (int i = 0; i < text.Length;)
        {
            if (text[i] != '<') { i++; continue; }
            int matched = -1;
            foreach (int special in AddedTokenIds)
                if (text.AsSpan(i).StartsWith(_tokens[special], StringComparison.Ordinal)) { matched = special; break; }
            if (matched < 0) { i++; continue; }
            if (i > start) result.AddRange(EncodeAho(text[start..i], ct));
            result.Add(matched); i += _tokens[matched].Length; start = i;
        }
        if (start < text.Length) result.AddRange(EncodeAho(text[start..], ct));
        return result.ToArray();
    }

    internal string InternalBoundaryText(string text)
    {
        int[] input = Scalars(text);
        var pfml = new List<int>(input.Length);
        int[] prefix = Scalars("<|plamo:");
        for (int i = 0; i < input.Length;)
        {
            int end = -1;
            if (input.AsSpan(i).StartsWith(prefix))
            {
                int j = i + prefix.Length;
                for (int count = 0; count <= 64 && j < input.Length; count++, j++)
                {
                    if (input[j] == '|' && j + 1 < input.Length && input[j + 1] == '>') { end = j + 2; break; }
                    if (input[j] == '|' || IsPythonWhitespace(input[j])) break;
                }
            }
            if (end < 0) pfml.Add(input[i++]);
            else { pfml.Add(Boundary); pfml.AddRange(input[i..end]); pfml.Add(Boundary); i = end; }
        }
        var output = new StringBuilder();
        for (int i = 0; i < pfml.Count;)
        {
            int j = i + 1;
            while (j < pfml.Count && pfml[j] == pfml[i]) j++;
            bool split = pfml[i] != 10 && j - i >= 4 || pfml[i] == 32 && j - i >= 2;
            if (split) output.Append((char)Boundary);
            for (; i < j; i++) output.Append(new Rune(pfml[i]));
            if (split) output.Append((char)Boundary);
        }
        return output.ToString();
    }

    internal int[] EncodeAho(string text, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        if (StrictUtf8.GetByteCount(text) > PlamoProfile.MaximumNormalizedBytes) throw new ArgumentException("Identity source exceeds defensive codec bound.", nameof(text));
        int[] data = Scalars(InternalBoundaryText(text));
        long[] scores = new long[data.Length + 1];
        int[] lengths = new int[data.Length], ids = new int[data.Length];
        for (int i = data.Length - 1; i >= 0; i--)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            if (data[i] == Boundary) { scores[i] = scores[i + 1]; lengths[i] = 1; ids[i] = -2; continue; }
            long best = long.MaxValue; int bestLength = 0, bestId = -1, node = 0;
            // Ascending traversal explicitly replaces ties with the longer prefix.
            for (int j = i; j < Math.Min(data.Length, i + 32) && _edges.TryGetValue((node, data[j]), out node); j++)
            {
                int token = _terminal[node];
                if (token < 0 || _costs[token] <= -20000000) continue;
                long candidate = scores[j + 1] - _costs[token];
                if (candidate <= best) { best = candidate; bestLength = j - i + 1; bestId = token; }
            }
            long fallback = scores[i + 1] + 10000000;
            if (fallback < best) { best = fallback; bestLength = 1; bestId = -1; }
            scores[i] = best; lengths[i] = bestLength; ids[i] = bestId;
        }
        var output = new List<int>();
        Span<byte> scalarBytes = stackalloc byte[4];
        for (int i = 0; i < data.Length; i += lengths[i])
        {
            if (ids[i] >= 0) output.Add(ids[i]);
            else if (ids[i] == -1) { int count = new Rune(data[i]).EncodeToUtf8(scalarBytes); for (int b = 0; b < count; b++) output.Add(_bytes[scalarBytes[b]]); }
        }
        return output.ToArray();
    }

    internal string Decode(IEnumerable<int> ids, bool skipSpecialTokens = true, bool spacesBetweenSpecialTokens = true)
    {
        ArgumentNullException.ThrowIfNull(ids);
        var segments = new List<string>();
        var bytes = new List<byte>();
        void Flush() { if (bytes.Count != 0) { segments.Add(Encoding.UTF8.GetString(bytes.ToArray())); bytes.Clear(); } }
        foreach (int id in ids)
        {
            string token = Token(id);
            if (skipSpecialTokens && id is 1 or 0 or 3 or 16) continue;
            if (id == 2) { Flush(); segments.Add(token); }
            else if (_byteValues[id] >= 0) bytes.Add((byte)_byteValues[id]);
            else bytes.AddRange(StrictUtf8.GetBytes(token));
        }
        Flush();
        return string.Join(spacesBetweenSpecialTokens ? " " : "", segments);
    }

    internal PlamoPreparedPrompt Prepare(string source, string? sourceLanguage = "en", string targetLanguage = "zh-hans", int maxNewTokens = 160, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        if (StrictUtf8.GetByteCount(source) > PlamoProfile.MaximumRawBytes) throw new ArgumentException("Raw source exceeds 65536 UTF-8 bytes.", nameof(source));
        int[] scalars = Scalars(source);
        if (scalars.All(IsPythonWhitespace)) throw new ArgumentException("Source is blank.", nameof(source));
        if (source.Contains("<|plamo:", StringComparison.Ordinal)) throw new ArgumentException("Reserved PFML source substring.", nameof(source));
        if (maxNewTokens is < 1 or > 160) throw new ArgumentOutOfRangeException(nameof(maxNewTokens));
        string? from = Language(sourceLanguage, true); string to = Language(targetLanguage, false)!;
        string prefix = "<|plamo:bos|><|plamo:tag|>dataset<|plamo:msg|>translation<|plamo:tag|>input" +
            (from is null ? "" : "<|plamo:key|>lang<|plamo:val|>" + from) + "<|plamo:msg|>";
        string prompt = prefix + source +
            "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>" + to + "<|plamo:msg|>";
        int[] sourceIds = Encode(source, ct), inputIds = Encode(prompt, ct);
        if (inputIds.Length > 512) throw new ArgumentException("Full formatted prompt exceeds 512 IDs.", nameof(source));
        return new(prompt, sourceIds, inputIds, from, to, maxNewTokens, Encode(prefix, ct));
    }

    private string? Language(string? language, bool optional)
    {
        if (language is null && optional) return null;
        if (language == "ja(easy)") language = "ja-easy";
        if (language is null || language != "ja-easy" && !_languages.ContainsKey(language)) throw new ArgumentException("Unsupported language code.", nameof(language));
        return language;
    }
}

internal sealed record PlamoPreparedPrompt(string Prompt, int[] SourceIds, int[] InputIds, string? SourceLanguage,
    string TargetLanguage, int MaxNewTokens, int[] TemplateIds);
