using System.Buffers;
using System.Text;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

internal sealed record HunyuanEncodedInput(string Prompt, int[] SourceIds, int[] PromptIds, int[] TemplateIds)
{
    internal int SourceTokenCount => SourceIds.Length;
    internal int InputCount => PromptIds.Length;
}

internal readonly record struct HunyuanAddedToken(int Id, string Content, bool Special,
    bool Normalized, bool SingleWord, bool LeftStrip, bool RightStrip);
internal readonly record struct HunyuanPiece(string Value, int Start, int End);
internal sealed record HunyuanSegment(string Text, int Start, int End, int? AddedId, HunyuanPiece[] Pieces);

/// <summary>The pinned identity-normalized, scalar-aware ordered Split + ByteLevel + rank-BPE codec.</summary>
internal sealed class HunyuanTokenizer
{
    private readonly string[] _tokens = new string[HunyuanProfile.VocabularySize];
    private readonly byte[][] _decodeBytes = new byte[HunyuanProfile.VocabularySize][];
    private readonly bool[] _special = new bool[HunyuanProfile.VocabularySize];
    private readonly int[] _byteIds = new int[256];
    private readonly char[] _byteCharacters = new char[256];
    private readonly Dictionary<char, byte> _characterBytes = new(256);
    private readonly Dictionary<ulong, Merge> _merges = new(119758);
    private readonly Dictionary<string, int[][]> _categories = new(StringComparer.Ordinal);
    private readonly Dictionary<string, string> _languages = new(StringComparer.Ordinal);
    private readonly HunyuanAddedToken[] _added;
    private readonly AddedNode _addedRoot = new();
    private readonly string _bos, _user, _assistant, _instruction;
    private readonly record struct Merge(int Rank, int Output);
    private sealed class AddedNode
    {
        internal readonly Dictionary<char, AddedNode> Children = new();
        internal int Id = -1;
    }

    internal HunyuanTokenizer(ReadOnlyMemory<byte> backendBytes, ReadOnlyMemory<byte> categoryBytes,
        ReadOnlyMemory<byte> promptBytes, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        // All inputs were already bounded by the exact schema and hashed twice by the loader.
        using var backend = JsonDocument.Parse(backendBytes, new JsonDocumentOptions { MaxDepth = 16 });
        using var categories = JsonDocument.Parse(categoryBytes, new JsonDocumentOptions { MaxDepth = 8 });
        using var prompt = JsonDocument.Parse(promptBytes, new JsonDocumentOptions { MaxDepth = 8 });
        ct.ThrowIfCancellationRequested();
        var vocabulary = new Dictionary<string, int>(120000, StringComparer.Ordinal);
        var model = backend.RootElement.GetProperty("model");
        foreach (var token in model.GetProperty("vocab").EnumerateObject())
        {
            ct.ThrowIfCancellationRequested();
            int id = token.Value.GetInt32();
            vocabulary.Add(token.Name, id);
            _tokens[id] = token.Name;
        }
        int next = 256;
        Array.Fill(_byteIds, -1);
        for (int value = 0; value < 256; value++)
        {
            bool visible = value is >= 33 and <= 126 or >= 161 and <= 172 or >= 174 and <= 255;
            char character = (char)(visible ? value : next++);
            _byteCharacters[value] = character;
            _characterBytes.Add(character, (byte)value);
            if (vocabulary.TryGetValue(character.ToString(), out int id)) _byteIds[value] = id;
        }
        int rank = 0;
        foreach (var pair in model.GetProperty("merges").EnumerateArray())
        {
            ct.ThrowIfCancellationRequested();
            string left = pair[0].GetString()!, right = pair[1].GetString()!;
            _merges.Add(Pair(vocabulary[left], vocabulary[right]), new(rank++, vocabulary[left + right]));
        }
        var added = backend.RootElement.GetProperty("added_tokens");
        _added = new HunyuanAddedToken[added.GetArrayLength()];
        int addedIndex = 0;
        foreach (var entry in added.EnumerateArray())
        {
            ct.ThrowIfCancellationRequested();
            int id = entry.GetProperty("id").GetInt32();
            string content = entry.GetProperty("content").GetString()!;
            var token = new HunyuanAddedToken(id, content, entry.GetProperty("special").GetBoolean(),
                entry.GetProperty("normalized").GetBoolean(), entry.GetProperty("single_word").GetBoolean(),
                entry.GetProperty("lstrip").GetBoolean(), entry.GetProperty("rstrip").GetBoolean());
            _added[addedIndex++] = token;
            _tokens[id] = content;
            _special[id] = token.Special;
            AddedNode node = _addedRoot;
            foreach (char character in content)
            {
                if (!node.Children.TryGetValue(character, out var child)) node.Children.Add(character, child = new());
                node = child;
            }
            node.Id = id;
        }
        for (int id = 0; id < _tokens.Length; id++)
        {
            ct.ThrowIfCancellationRequested();
            _decodeBytes[id] = TokenBytes(_tokens[id]);
        }
        foreach (var pattern in categories.RootElement.GetProperty("patterns").EnumerateObject())
        {
            ct.ThrowIfCancellationRequested();
            _categories.Add(pattern.Name, pattern.Value.GetProperty("ranges").EnumerateArray()
                .Select(x => new[] { x[0].GetInt32(), x[1].GetInt32() }).ToArray());
        }
        var p = prompt.RootElement;
        _bos = p.GetProperty("bos").GetString()!;
        _user = p.GetProperty("userMarker").GetString()!;
        _assistant = p.GetProperty("assistantMarker").GetString()!;
        _instruction = p.GetProperty("instruction").GetString()!;
        foreach (var language in p.GetProperty("languages").EnumerateObject())
        {
            ct.ThrowIfCancellationRequested();
            _languages.Add(language.Name, language.Value.GetString()!);
        }
        ct.ThrowIfCancellationRequested();
    }

    internal IReadOnlyList<HunyuanAddedToken> AddedTokens => Array.AsReadOnly(_added);
    internal IReadOnlyList<int> SingleByteIds => Array.AsReadOnly(_byteIds);
    internal string Token(int id) => _tokens[id];

    internal HunyuanEncodedInput EncodeInput(string source, string sourceLanguage, string targetLanguage, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(source);
        CheckLanguage(sourceLanguage);
        string target = CheckLanguage(targetLanguage);
        CheckUnicodeAndBytes(source, HunyuanProfile.MaximumRawBytes, ct);
        int[] sourceIds = EncodeCore(source, ct);
        // Replace the target before inserting source, so source text containing placeholders is literal.
        string instruction = _instruction.Replace("{target}", target, StringComparison.Ordinal);
        string prefix = _bos + _user + instruction[..instruction.IndexOf("{source}", StringComparison.Ordinal)];
        string rendered = _bos + _user + instruction.Replace("{source}", source, StringComparison.Ordinal) + _assistant;
        CheckUnicodeAndBytes(rendered, HunyuanProfile.MaximumNormalizedBytes, ct);
        int[] promptIds = EncodeCore(rendered, ct);
        if (promptIds.Length > HunyuanProfile.MaximumPromptTokens)
            throw new EngineException(EngineError.InputLimitExceeded, "The complete formatted Hunyuan prompt exceeds 512 tokens.", "prompt");
        ct.ThrowIfCancellationRequested();
        return new(rendered, sourceIds, promptIds, EncodeCore(prefix, ct));
    }

    private string CheckLanguage(string language)
    {
        if (language is null || !_languages.TryGetValue(language, out string? name))
            throw new EngineException(EngineError.UnsupportedProfile, "Unsupported case-sensitive Hunyuan language code.", "language");
        return name;
    }

    internal string Normalize(string text, CancellationToken ct = default)
    {
        CheckUnicodeAndBytes(text, HunyuanProfile.MaximumRawBytes, ct);
        // The source normalizer is an empty Sequence. Its 262144-byte normalized bound is
        // unreachable for standalone source under the stricter 65536-byte raw bound.
        return text;
    }

    internal int[] Encode(string text, CancellationToken ct = default)
    {
        CheckUnicodeAndBytes(text, HunyuanProfile.MaximumRawBytes, ct);
        return EncodeCore(text, ct);
    }

    private int[] EncodeCore(string text, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var result = new List<int>();
        foreach (var segment in SegmentsCore(text, ct))
        {
            ct.ThrowIfCancellationRequested();
            if (segment.AddedId is int id) result.Add(id);
            else foreach (var piece in segment.Pieces) AppendBpe(piece.Value, result, ct);
        }
        ct.ThrowIfCancellationRequested();
        return result.ToArray();
    }

    internal HunyuanSegment[] Segments(string text, CancellationToken ct = default)
    {
        CheckUnicodeAndBytes(text, HunyuanProfile.MaximumRawBytes, ct);
        return SegmentsCore(text, ct);
    }

    private HunyuanSegment[] SegmentsCore(string text, CancellationToken ct)
    {
        var result = new List<HunyuanSegment>();
        int ordinaryStart = 0, ordinaryScalar = 0, scalar = 0;
        for (int i = 0; i < text.Length;)
        {
            ct.ThrowIfCancellationRequested();
            AddedNode node = _addedRoot;
            int matchId = -1, matchEnd = i;
            for (int end = i; end < text.Length && node.Children.TryGetValue(text[end], out node!); end++)
            {
                if (node.Id >= 0) { matchId = node.Id; matchEnd = end + 1; }
            }
            if (matchId >= 0)
            {
                if (i > ordinaryStart)
                {
                    string ordinary = text[ordinaryStart..i];
                    result.Add(new(ordinary, ordinaryScalar, scalar, null, PreTokenizeCore(ordinary, ct)));
                }
                string literal = text[i..matchEnd];
                int endScalar = scalar + literal.EnumerateRunes().Count();
                result.Add(new(literal, scalar, endScalar, matchId, []));
                i = ordinaryStart = matchEnd;
                scalar = ordinaryScalar = endScalar;
            }
            else
            {
                i += Rune.GetRuneAt(text, i).Utf16SequenceLength;
                scalar++;
            }
        }
        if (ordinaryStart < text.Length)
        {
            string ordinary = text[ordinaryStart..];
            result.Add(new(ordinary, ordinaryScalar, scalar, null, PreTokenizeCore(ordinary, ct)));
        }
        ct.ThrowIfCancellationRequested();
        return result.ToArray();
    }

    internal HunyuanPiece[] PreTokenize(string text, CancellationToken ct = default)
    {
        CheckUnicodeAndBytes(text, HunyuanProfile.MaximumRawBytes, ct);
        return PreTokenizeCore(text, ct);
    }

    private HunyuanPiece[] PreTokenizeCore(string text, CancellationToken ct)
    {
        int[] scalars = text.EnumerateRunes().Select(r => r.Value).ToArray();
        var ranges = new List<(int Start, int End)>();
        if (scalars.Length > 0) ranges.Add((0, scalars.Length));
        for (int stage = 0; stage < 3; stage++)
        {
            var split = new List<(int Start, int End)>();
            foreach (var range in ranges)
            {
                int unmatched = range.Start;
                for (int i = range.Start; i < range.End;)
                {
                    ct.ThrowIfCancellationRequested();
                    int end = Match(scalars, i, range.End, stage);
                    if (end == i) { i++; continue; }
                    if (unmatched < i) split.Add((unmatched, i));
                    split.Add((i, end));
                    unmatched = i = end;
                }
                if (unmatched < range.End) split.Add((unmatched, range.End));
            }
            ranges = split;
        }
        var result = new HunyuanPiece[ranges.Count];
        Span<byte> buffer = stackalloc byte[4];
        for (int i = 0; i < result.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            var range = ranges[i];
            var value = new StringBuilder();
            for (int j = range.Start; j < range.End; j++)
            {
                int bytes = new Rune(scalars[j]).EncodeToUtf8(buffer);
                for (int k = 0; k < bytes; k++) value.Append(_byteCharacters[buffer[k]]);
            }
            result[i] = new(value.ToString(), range.Start, range.End);
        }
        ct.ThrowIfCancellationRequested();
        return result;
    }

    private int Match(int[] text, int start, int end, int stage)
    {
        int current = text[start], at = start;
        if (stage == 0)
        {
            while (at < end && at - start < 3 && Category(text[at], "N")) at++;
            return at;
        }
        if (stage == 1)
        {
            while (at < end && text[at] is >= 0x4e00 and <= 0x9fa5 or >= 0x3040 and <= 0x309f or >= 0x30a0 and <= 0x30ff) at++;
            return at;
        }
        // Published alternation 1: ASCII punctuation followed by ASCII letters.
        if (current < 128 && "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~".Contains((char)current))
        {
            at = start + 1;
            while (at < end && AsciiLetter(text[at])) at++;
            if (at > start + 1) return at;
        }
        // Alternation 2: greedy optional prefix, with backtracking when no L/M follows.
        at = start;
        if (!Newline(current) && !Category(current, "L") && !PunctuationOrSymbol(current)) at++;
        int letters = at;
        while (at < end && LetterOrMark(text[at])) at++;
        if (at > letters) return at;
        at = start;
        while (at < end && LetterOrMark(text[at])) at++;
        if (at > start) return at;
        // Alternation 3: optional ASCII space, P/S run, then CR/LF run.
        at = start + (current == 32 ? 1 : 0);
        int punctuation = at;
        while (at < end && PunctuationOrSymbol(text[at])) at++;
        if (at > punctuation)
        {
            while (at < end && Newline(text[at])) at++;
            return at;
        }
        // Alternations 4–6 share the whitespace run. The first stops at the last
        // newline; the lookahead in the second can backtrack one whitespace scalar.
        at = start;
        int lastNewline = start;
        while (at < end && Category(text[at], "Whitespace"))
        {
            if (Newline(text[at])) lastNewline = at + 1;
            at++;
        }
        if (lastNewline > start) return lastNewline;
        if (at == end || at - start <= 1) return at;
        return at - 1;
    }

    private bool LetterOrMark(int value) => Category(value, "L") || Category(value, "M");
    private bool PunctuationOrSymbol(int value) => Category(value, "P") || Category(value, "S");
    private static bool AsciiLetter(int value) => value is >= 65 and <= 90 or >= 97 and <= 122;
    private static bool Newline(int value) => value is 10 or 13;
    private bool Category(int value, string name)
    {
        var ranges = _categories[name];
        int low = 0, high = ranges.Length - 1;
        while (low <= high)
        {
            int middle = (low + high) >>> 1;
            if (value < ranges[middle][0]) high = middle - 1;
            else if (value > ranges[middle][1]) low = middle + 1;
            else return true;
        }
        return false;
    }

    private readonly record struct Candidate(int Left, int Right, int LeftVersion, int RightVersion, int Output);
    private void AppendBpe(string word, List<int> result, CancellationToken ct)
    {
        // ByteLevel has already run. Missing byte entries (notably CR) disappear here,
        // after all ordered regex splits, exactly as the no-unk/no-fallback source BPE.
        int[] ids = new int[word.Length], next = new int[word.Length], previous = new int[word.Length], version = new int[word.Length];
        int length = 0;
        foreach (char character in word)
        {
            ct.ThrowIfCancellationRequested();
            int id = _byteIds[_characterBytes[character]];
            if (id < 0) continue;
            ids[length] = id;
            previous[length] = length - 1;
            next[length] = length + 1;
            length++;
        }
        if (length == 0) return;
        next[length - 1] = -1;
        var queue = new PriorityQueue<Candidate, (int Rank, int Left)>();
        void Enqueue(int left)
        {
            if (left < 0 || next[left] < 0) return;
            int right = next[left];
            if (_merges.TryGetValue(Pair(ids[left], ids[right]), out var merge))
                queue.Enqueue(new(left, right, version[left], version[right], merge.Output), (merge.Rank, left));
        }
        for (int i = 0; i < length - 1; i++) Enqueue(i);
        while (queue.TryDequeue(out var candidate, out _))
        {
            ct.ThrowIfCancellationRequested();
            int left = candidate.Left, right = candidate.Right;
            if (next[left] != right || version[left] != candidate.LeftVersion || version[right] != candidate.RightVersion) continue;
            ids[left] = candidate.Output;
            version[left]++;
            version[right]++;
            next[left] = next[right];
            if (next[left] >= 0) previous[next[left]] = left;
            Enqueue(previous[left]);
            Enqueue(left);
        }
        for (int i = 0; i >= 0; i = next[i]) result.Add(ids[i]);
    }

    private static ulong Pair(int left, int right) => ((ulong)(uint)left << 32) | (uint)right;

    private byte[] TokenBytes(string text)
    {
        var bytes = new List<byte>(text.Length);
        Span<byte> buffer = stackalloc byte[4];
        foreach (Rune rune in text.EnumerateRunes())
        {
            if (rune.IsBmp && _characterBytes.TryGetValue((char)rune.Value, out byte value)) bytes.Add(value);
            else
            {
                int length = rune.EncodeToUtf8(buffer);
                for (int i = 0; i < length; i++) bytes.Add(buffer[i]);
            }
        }
        return bytes.ToArray();
    }

    internal string Decode(ReadOnlySpan<int> ids, bool skipSpecial = true, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        // Decoder byte fragments must be joined before UTF-8 replacement decoding,
        // including across skipped special IDs and through nonspecial added literals.
        var bytes = new List<byte>();
        foreach (int id in ids)
        {
            ct.ThrowIfCancellationRequested();
            if ((uint)id >= (uint)_tokens.Length) throw new ArgumentOutOfRangeException(nameof(ids));
            if (!skipSpecial || !_special[id]) bytes.AddRange(_decodeBytes[id]);
        }
        ct.ThrowIfCancellationRequested();
        string result = Encoding.UTF8.GetString(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(bytes));
        ct.ThrowIfCancellationRequested();
        return result;
    }

    private static void CheckUnicodeAndBytes(string text, int maximum, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(text);
        // Reject huge UTF-16 inputs before any scan/allocation. UTF-8 uses at least one byte per char.
        if (text.Length > maximum) throw new EngineException(EngineError.InputLimitExceeded, "Hunyuan UTF-8 input bound exceeded.", "source");
        int bytes = 0;
        for (int offset = 0; offset < text.Length;)
        {
            ct.ThrowIfCancellationRequested();
            if (Rune.DecodeFromUtf16(text.AsSpan(offset), out Rune scalar, out int consumed) != OperationStatus.Done)
                throw new ArgumentException("Hunyuan input contains invalid Unicode.", nameof(text));
            bytes += scalar.Utf8SequenceLength;
            if (bytes > maximum) throw new EngineException(EngineError.InputLimitExceeded, "Hunyuan UTF-8 input bound exceeded.", "source");
            offset += consumed;
        }
        ct.ThrowIfCancellationRequested();
    }
}
