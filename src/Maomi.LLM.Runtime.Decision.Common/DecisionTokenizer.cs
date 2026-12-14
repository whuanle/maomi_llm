using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Decision;

/// <summary>Closed tokenizer algorithms used by the qualified model modules. No downloads or native backend.</summary>
public sealed class DecisionTokenizer : IDisposable
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly Dictionary<string, Piece> _pieces = new(StringComparer.Ordinal);
    private readonly Dictionary<string, int> _vocab = new(StringComparer.Ordinal);
    private readonly Dictionary<ulong, Merge> _merges = new();
    private readonly SpecialNode _special = new();
    private readonly bool _unigram;
    private readonly byte[]? _normalizer;
    private readonly int _trieBytes;
    private readonly int _maxPieceChars;
    private readonly double _unknownScore;
    private readonly int[] _byteTokens = new int[256];
    private readonly string[] _idPieces;
    private bool _disposed;
    public DecisionTokenizer(ReadOnlySpan<byte> json)
    {
        var reader = new Utf8JsonReader(json); using var doc = JsonDocument.ParseValue(ref reader);
        JsonElement root = doc.RootElement, model = root.GetProperty("model"), vocab = model.GetProperty("vocab");
        _unigram = model.GetProperty("type").GetString() == "Unigram";
        if (_unigram)
        {
            if (model.GetProperty("unk_id").GetInt32() != 3 || model.GetProperty("byte_fallback").GetBoolean()) throw new ArgumentException("Unsupported Unigram profile.");
            int id = 0; double minimum = 0;
            foreach (var row in vocab.EnumerateArray())
            {
                string text = row[0].GetString()!; double score = row[1].GetDouble();
                _pieces.Add(text, new(id++, score)); _maxPieceChars = Math.Max(_maxPieceChars, text.Length); minimum = Math.Min(minimum, score);
            }
            _unknownScore = minimum - 10;
            _idPieces = new string[id];
            foreach (var pair in _pieces) _idPieces[pair.Value.Id] = pair.Key;
            _normalizer = Convert.FromBase64String(root.GetProperty("normalizer").GetProperty("precompiled_charsmap").GetString()!);
            _trieBytes = BinaryPrimitives.ReadInt32LittleEndian(_normalizer);
            if (_trieBytes <= 0 || _trieBytes % 4 != 0 || _trieBytes > _normalizer.Length - 4) throw new ArgumentException("Malformed Darts normalization table.");
        }
        else
        {
            _idPieces = [];
            if (model.GetProperty("type").GetString() != "BPE" || !model.GetProperty("byte_fallback").GetBoolean() || model.GetProperty("ignore_merges").GetBoolean()) throw new ArgumentException("Unsupported BPE profile.");
            foreach (var item in vocab.EnumerateObject()) _vocab.Add(item.Name, item.Value.GetInt32());
            int rank = 0;
            foreach (var pair in model.GetProperty("merges").EnumerateArray())
            {
                string left = pair[0].GetString()!, right = pair[1].GetString()!;
                ulong key = Pair(_vocab[left], _vocab[right]);
                // The frozen model can list multiple decompositions of the same merged vocabulary token.
                _merges.TryAdd(key, new(rank++, _vocab[left + right]));
            }
            for (int b = 0; b < 256; b++)
                _byteTokens[b] = _vocab.TryGetValue($"<0x{b:X2}>", out int encoded) ? encoded :
                    _vocab.TryGetValue(((char)b).ToString(), out int literal) ? literal : -1;
        }
        foreach (var item in root.GetProperty("added_tokens").EnumerateArray())
        {
            if (item.GetProperty("single_word").GetBoolean() || item.GetProperty("normalized").GetBoolean() || item.GetProperty("rstrip").GetBoolean()) throw new ArgumentException("Unsupported added-token behavior.");
            SpecialNode node = _special;
            foreach (char c in item.GetProperty("content").GetString()!)
            { if (!node.Children.TryGetValue(c, out var next)) node.Children.Add(c, next = new()); node = next; }
            node.Id = item.GetProperty("id").GetInt32(); node.LeftStrip = item.GetProperty("lstrip").GetBoolean();
        }
    }
    public bool IsUnigram => _unigram;
    public int BosId => _unigram ? 0 : 2;
    public int EosId => _unigram ? 2 : 1;
    /// <summary>Frozen Unigram Metaspace decoder used by the upstream Verdict window protocol.</summary>
    public string DecodeUnigram(ReadOnlySpan<int> ids, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!_unigram) throw new NotSupportedException("Only the closed Verdict Unigram decoder is supported.");
        StringBuilder text = new();
        foreach (int id in ids)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if ((uint)id >= _idPieces.Length) throw new ArgumentOutOfRangeException(nameof(ids));
            text.Append(_idPieces[id].Replace('▁', ' '));
        }
        if (text.Length > 0 && text[0] == ' ') text.Remove(0, 1);
        // The pinned HF tokenizer_config enables this exact ordered cleanup after Metaspace decode.
        string decoded = text.ToString().Replace(" .", ".", StringComparison.Ordinal).Replace(" ?", "?", StringComparison.Ordinal)
            .Replace(" !", "!", StringComparison.Ordinal).Replace(" ,", ",", StringComparison.Ordinal)
            .Replace(" ' ", "'", StringComparison.Ordinal).Replace(" n't", "n't", StringComparison.Ordinal)
            .Replace(" 'm", "'m", StringComparison.Ordinal).Replace(" 's", "'s", StringComparison.Ordinal)
            .Replace(" 've", "'ve", StringComparison.Ordinal).Replace(" 're", "'re", StringComparison.Ordinal);
        cancellationToken.ThrowIfCancellationRequested(); return decoded;
    }
    public int[] Encode(string text, bool addSpecialTokens = true, int maxTokens = 512, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested(); DecisionText.Validate(text, 32768);
        if (maxTokens is < 1 or > 32768) throw new ArgumentOutOfRangeException(nameof(maxTokens));
        List<int> output = new(Math.Min(Math.Min(maxTokens, 512), text.Length + 3));
        // A word drains its merge queue completely before the next one starts.
        PriorityQueue<Edge, (int Rank, int Position)>? queue = _unigram ? null : new();
        if (addSpecialTokens) Add(output, maxTokens, BosId);
        int start = 0;
        for (int i = 0; i < text.Length;)
        {
            cancellationToken.ThrowIfCancellationRequested();
            SpecialNode node = _special; SpecialNode? matched = null; int end = i;
            for (int k = i; k < text.Length && node.Children.TryGetValue(text[k], out var next); k++)
            { node = next; if (node.Id >= 0) { matched = node; end = k + 1; } }
            if (matched is null) { i++; continue; }
            int plainEnd = i;
            if (matched.LeftStrip) while (plainEnd > start && char.IsWhiteSpace(text[plainEnd - 1])) plainEnd--;
            Plain(text[start..plainEnd]); Add(output, maxTokens, matched.Id); start = i = end;
        }
        Plain(text[start..]);
        if (addSpecialTokens) Add(output, maxTokens, EosId);
        cancellationToken.ThrowIfCancellationRequested(); return output.ToArray();

        void Plain(string value)
        {
            if (value.Length == 0) return;
            if (_unigram)
            {
                string normalized = Normalize(value, cancellationToken);
                int p = 0;
                while (p < normalized.Length)
                {
                    while (p < normalized.Length && char.IsWhiteSpace(normalized[p])) p++;
                    int begin = p; while (p < normalized.Length && !char.IsWhiteSpace(normalized[p])) p++;
                    if (p > begin) Unigram(normalized.AsSpan(begin, p - begin), output, maxTokens, cancellationToken);
                }
            }
            else
            {
                int prefix = value[0] is ' ' or '▁' ? 0 : 1;
                int length = value.Length + prefix;
                Span<char> normalized = length <= 256 ? stackalloc char[length] : new char[length];
                if (prefix != 0) normalized[0] = '▁';
                value.AsSpan().Replace(normalized[prefix..], ' ', '▁');
                int begin = 0;
                for (int p = 1; p <= normalized.Length; p++)
                    if (p == normalized.Length || normalized[p] == '▁')
                    { Bpe(normalized[begin..p], output, maxTokens, queue!, cancellationToken); begin = p; }
            }
        }
    }
    private static void Add(List<int> output, int maxTokens, int id)
    {
        if (output.Count >= maxTokens) throw new EngineException(EngineError.InputLimitExceeded, "Token count exceeds the configured bound; no truncation.", "tokens");
        output.Add(id);
    }
    private string Normalize(string input, CancellationToken ct)
    {
        Span<byte> bytes = input.Length <= 256 ? stackalloc byte[input.Length * 3] : new byte[Utf8.GetByteCount(input)];
        bytes = bytes[..Utf8.GetBytes(input, bytes)];
        // Delay copying until the first Darts substitution. Plain text still visits every trie entry.
        using var output = new MemoryStream();
        bool changed = false;
        for (int p = 0; p < bytes.Length;)
        {
            ct.ThrowIfCancellationRequested(); uint node = Offset(Unit(0)); int consumed = 0, value = -1;
            for (int i = p; i < bytes.Length; i++)
            {
                uint index = node ^ bytes[i]; if (index >= _trieBytes / 4) break;
                uint unit = Unit(index); if ((unit & 0x800000ffU) != bytes[i]) break;
                node = index ^ Offset(unit); if (node >= _trieBytes / 4) throw new InvalidDataException("Invalid normalization trie.");
                if ((unit & 0x100) != 0) { consumed = i - p + 1; value = checked((int)(Unit(node) & 0x7fffffff)); }
            }
            if (value >= 0)
            {
                int pos = checked(4 + _trieBytes + value); var tail = _normalizer.AsSpan(pos); int end = tail.IndexOf((byte)0);
                if (end < 0) throw new InvalidDataException("Invalid normalization string table.");
                if (!changed) { output.Write(bytes[..p]); changed = true; }
                output.Write(tail[..end]); p += consumed;
            }
            else
            {
                int length = bytes[p] < 128 ? 1 : bytes[p] < 224 ? 2 : bytes[p] < 240 ? 3 : 4;
                if (changed) output.Write(bytes.Slice(p, length));
                p += length;
            }
            if (output.Length > 1024 * 1024) throw new EngineException(EngineError.InputLimitExceeded, "Normalized text exceeds bounded state.", "input");
        }
        return changed ? Utf8.GetString(output.GetBuffer().AsSpan(0, (int)output.Length)) : input;
        uint Unit(uint index) => BinaryPrimitives.ReadUInt32LittleEndian(_normalizer.AsSpan(checked(4 + (int)index * 4), 4));
        static uint Offset(uint unit) => (unit >> 10) << (int)((unit & 0x200) >> 6);
    }
    private struct PathNode(double score, int previous, int id)
    {
        internal double Score = score;
        internal int Previous = previous, Id = id;
        internal void Update(double score, int previous, int id)
        {
            if (score > Score) this = new(score, previous, id);
        }
    }
    private void Unigram(ReadOnlySpan<char> word, List<int> output, int maxTokens, CancellationToken ct)
    {
        int length = word.Length + 1;
        Span<char> text = length <= 128 ? stackalloc char[length] : new char[length];
        text[0] = '▁';
        word.CopyTo(text[1..]);
        Span<PathNode> path = length <= 128 ? stackalloc PathNode[length + 1] : new PathNode[length + 1];
        path.Fill(new(double.NegativeInfinity, 0, 0));
        path[0] = default;
#if NET8_0
        var lookup = _pieces.StringKeysFor();
#else
        var lookup = _pieces.GetAlternateLookup<ReadOnlySpan<char>>();
#endif
        for (int start = 0; start < text.Length; start++)
        {
            double score = path[start].Score;
            if (double.IsNegativeInfinity(score)) continue; ct.ThrowIfCancellationRequested();
            int rune = char.IsHighSurrogate(text[start]) ? 2 : 1; bool single = false;
            for (int n = 1; n <= Math.Min(_maxPieceChars, text.Length - start); n++)
                if (lookup.TryGetValue(text.Slice(start, n), out var piece))
                { if (n == rune) single = true; path[start + n].Update(score + piece.Score, start, piece.Id); }
            if (!single) path[start + rune].Update(score + _unknownScore, start, 3);
        }
        // Unknown runs fuse within one word only. Reversing that word preserves the runs.
        int first = output.Count;
        for (int at = text.Length; at > 0; at = path[at].Previous)
        {
            int id = path[at].Id;
            if (id != 3 || output.Count == first || output[^1] != 3) Add(output, maxTokens, id);
        }
        output.Reverse(first, output.Count - first);
    }
    private struct Symbol
    {
        internal int Id, Next, Previous;
    }
    private void Bpe(ReadOnlySpan<char> text, List<int> output, int maxTokens,
        PriorityQueue<Edge, (int Rank, int Position)> queue, CancellationToken ct)
    {
        // Each scalar produces one ID or one per UTF-8 byte. Three bytes per UTF-16 code unit suffice.
        Span<Symbol> symbols = text.Length <= 64 ? stackalloc Symbol[3 * text.Length] : new Symbol[Utf8.GetByteCount(text)];
        Span<byte> bytes = stackalloc byte[4];
        int length = 0;
#if NET8_0
        var lookup = _vocab.StringKeysFor();
#else
        var lookup = _vocab.GetAlternateLookup<ReadOnlySpan<char>>();
#endif
        for (int p = 0; p < text.Length;)
        {
            ct.ThrowIfCancellationRequested(); int n = char.IsHighSurrogate(text[p]) ? 2 : 1;
            if (lookup.TryGetValue(text.Slice(p, n), out int id)) symbols[length++].Id = id;
            else
            {
                int count = Utf8.GetBytes(text.Slice(p, n), bytes);
                for (int b = 0; b < count; b++)
                { int token = _byteTokens[bytes[b]]; if (token < 0) throw new InvalidDataException("Missing required UTF-8 fallback byte."); symbols[length++].Id = token; }
            }
            p += n;
        }
        for (int i = 0; i < length; i++) { symbols[i].Next = i + 1 < length ? i + 1 : -1; symbols[i].Previous = i - 1; }
        for (int i = 0; i < length; i++) Enqueue(symbols, i);
        while (queue.TryDequeue(out var edge, out _))
        {
            ct.ThrowIfCancellationRequested(); int left = edge.Position, right = symbols[left].Next;
            if (symbols[left].Id != edge.Left || right < 0 || symbols[right].Id != edge.Right) continue;
            symbols[left].Id = edge.Result;
            symbols[right].Id = -1;
            symbols[left].Next = symbols[right].Next;
            if (symbols[right].Next >= 0) symbols[symbols[right].Next].Previous = left;
            if (symbols[left].Previous >= 0) Enqueue(symbols, symbols[left].Previous);
            Enqueue(symbols, left);
        }
        for (int p = 0; p >= 0; p = symbols[p].Next) Add(output, maxTokens, symbols[p].Id);
        void Enqueue(ReadOnlySpan<Symbol> items, int p)
        {
            int right = items[p].Next;
            if (right >= 0 && items[p].Id >= 0 && _merges.TryGetValue(Pair(items[p].Id, items[right].Id), out var merge))
                queue.Enqueue(new(p, items[p].Id, items[right].Id, merge.Result), (merge.Rank, p));
        }
    }
    private static ulong Pair(int left, int right) => ((ulong)(uint)left << 32) | (uint)right;
    private readonly record struct Piece(int Id, double Score);
    private readonly record struct Merge(int Rank, int Result);
    private readonly record struct Edge(int Position, int Left, int Right, int Result);
    private sealed class SpecialNode { internal readonly Dictionary<char, SpecialNode> Children = new(); internal int Id = -1; internal bool LeftStrip; }
    public void Dispose() { _disposed = true; _pieces.Clear(); _vocab.Clear(); _merges.Clear(); _special.Children.Clear(); }
}
