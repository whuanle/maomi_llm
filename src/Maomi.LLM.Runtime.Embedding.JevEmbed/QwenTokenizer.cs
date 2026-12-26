using System.Buffers;
using System.Text;
using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

internal sealed class QwenTokenizer : IDisposable
{
    internal const int MaxUtf8Bytes = 65536, EosId = 151643;
    private Dictionary<ulong, Merge>? _merges;
    private readonly int[] _byteIds;
    private readonly AddedToken[] _added;
    private readonly UnicodeCategories _categories;
    private readonly record struct AddedToken(string Text, int Id);
    private readonly record struct Merge(int Rank, int Id);
    private readonly record struct Candidate(int Left, int Right, int LeftVersion, int RightVersion);
    internal ReadOnlySpan<int> ByteIds => _byteIds;
    internal IEnumerable<(string Text, int Id)> AddedTokens => _added.Select(t => (t.Text, t.Id));
    internal IEnumerable<(ulong Key, int Rank, int Id)> EnumerateMerges()
    {
        foreach (var pair in _merges!)
            yield return (pair.Key, pair.Value.Rank, pair.Value.Id);
    }

    internal QwenTokenizer(ReadOnlyMemory<byte> bytes, CancellationToken ct)
    {
        // Both frozen payloads are SHA-256 checked before this constructor. Only
        // the small added-token array needs a DOM. Never retain the source bytes.
        ct.ThrowIfCancellationRequested();
        var reader = new Utf8JsonReader(bytes.Span, new JsonReaderOptions { MaxDepth = 32 });
        Expect(ref reader, JsonTokenType.StartObject);
        FindProperty(ref reader, "added_tokens"u8);
        using (var added = JsonDocument.ParseValue(ref reader))
        {
            _added = added.RootElement.EnumerateArray()
                .Select(t => new AddedToken(t.GetProperty("content").GetString()!, t.GetProperty("id").GetInt32()))
                .OrderByDescending(t => t.Text.Length).ToArray();
        }
        FindProperty(ref reader, "model"u8);
        FindProperty(ref reader, "vocab"u8);

        const int byteCount = 256, mergeCount = EosId - byteCount;
        var keys = new TokenSlice[EosId];
        var comparer = new TokenComparer(bytes);
        var vocab = new Dictionary<TokenSlice, int>(EosId, comparer);
        Dictionary<char, int> singles = new(byteCount);
        for (int id = 0; id < keys.Length; id++)
        {
            ct.ThrowIfCancellationRequested();
            Expect(ref reader, JsonTokenType.PropertyName);
            keys[id] = Slice(ref reader);
            vocab.Add(keys[id], id);
            if (id < byteCount) singles.Add(reader.GetString()!.Single(), id);
            Expect(ref reader, JsonTokenType.Number);
            if (reader.GetInt32() != id) throw InvalidTokenizer();
        }
        Expect(ref reader, JsonTokenType.EndObject);
        _byteIds = Array.ConvertAll(ByteAlphabet(), c => singles[c]);

        FindProperty(ref reader, "merges"u8);
        _merges = new(mergeCount);
        for (int rank = 0; rank < mergeCount; rank++)
        {
            ct.ThrowIfCancellationRequested();
            Expect(ref reader, JsonTokenType.StartArray);
            Expect(ref reader, JsonTokenType.String);
            var left = Slice(ref reader);
            Expect(ref reader, JsonTokenType.String);
            var right = Slice(ref reader);
            Expect(ref reader, JsonTokenType.EndArray);
            // Both profiles use exactly the same JSON escaping in both tables.
            // Check the concatenation against the result at this rank in place.
            int id = byteCount + rank;
            var result = comparer.View(keys[id]);
            if (result.Length != left.Length + right.Length ||
                !result.StartsWith(comparer.View(left)) || !result.EndsWith(comparer.View(right)))
                throw InvalidTokenizer();
            _merges.Add(Key(vocab[left], vocab[right]), new(rank, id));
        }
        Expect(ref reader, JsonTokenType.EndArray);
        _categories = new();
        ct.ThrowIfCancellationRequested();
    }

    private static InvalidOperationException InvalidTokenizer() => new("Unexpected frozen Qwen tokenizer layout.");

    private static void Expect(ref Utf8JsonReader reader, JsonTokenType type)
    {
        if (!reader.Read() || reader.TokenType != type) throw InvalidTokenizer();
    }

    private static void FindProperty(ref Utf8JsonReader reader, ReadOnlySpan<byte> name)
    {
        while (reader.Read() && reader.TokenType == JsonTokenType.PropertyName)
        {
            bool found = reader.ValueTextEquals(name);
            if (!reader.Read()) throw InvalidTokenizer();
            if (found) return;
            reader.Skip();
        }
        throw InvalidTokenizer();
    }

    private readonly record struct TokenSlice(int Offset, int Length);
    private static TokenSlice Slice(ref Utf8JsonReader reader) =>
        new(checked((int)reader.TokenStartIndex + 1), reader.ValueSpan.Length);

    private sealed class TokenComparer(ReadOnlyMemory<byte> source) : IEqualityComparer<TokenSlice>
    {
        internal ReadOnlySpan<byte> View(TokenSlice slice) => source.Span.Slice(slice.Offset, slice.Length);
        public bool Equals(TokenSlice x, TokenSlice y) => View(x).SequenceEqual(View(y));
        public int GetHashCode(TokenSlice token)
        {
            HashCode hash = new();
            hash.AddBytes(View(token));
            return hash.ToHashCode();
        }
    }

    private static char[] ByteAlphabet()
    {
        char[] chars = new char[256]; int extra = 256;
        for (int i = 0; i < chars.Length; i++) chars[i] = (char)(i is >= 33 and <= 126 or >= 161 and <= 172 or >= 174 and <= 255 ? i : extra++);
        return chars;
    }
    internal int Encode(string input, Span<int> ids, bool rejectTruncation, out bool truncated, out int originalTotal, CancellationToken ct, bool strip = true)
    {
        ObjectDisposedException.ThrowIf(_merges is null, this);
        ArgumentNullException.ThrowIfNull(input); ct.ThrowIfCancellationRequested();
        // Validate the entire original string, even a tail that would later be stripped or token-truncated.
        int rawBytes = ValidateUtf16AndCountBytes(input, ct);
        if (rawBytes > MaxUtf8Bytes) throw Limit("Input exceeds 65,536 UTF-8 bytes.");
        if (ids.Length < JevEmbedSpec.MaxTokens) throw new ArgumentException("1024 token slots are required.", nameof(ids));
        int first = 0, last = input.Length;
        if (strip)
        {
            while (first < last && UnicodeCategories.Strip(input[first])) first++;
            while (last > first && UnicodeCategories.Strip(input[last - 1])) last--;
        }
        var writer = new TokenWriter(ids); BpeWorkspace workspace = new(); int normalizedBytes = 0;
        int position = first, ordinaryStart = first;
        while (position < last)
        {
            ct.ThrowIfCancellationRequested(); AddedToken? match = null;
            foreach (var token in _added)
                if (position + token.Text.Length <= last && input.AsSpan(position, token.Text.Length).SequenceEqual(token.Text)) { match = token; break; }
            if (match is { } special)
            {
                Ordinary(input.AsSpan(ordinaryStart, position - ordinaryStart), ref writer, workspace, ref normalizedBytes, ct);
                writer.Add(special.Id); position += special.Text.Length; ordinaryStart = position;
            }
            else position += char.IsHighSurrogate(input[position]) ? 2 : 1;
        }
        Ordinary(input.AsSpan(ordinaryStart, last - ordinaryStart), ref writer, workspace, ref normalizedBytes, ct);
        originalTotal = checked(writer.Total + 1); truncated = originalTotal > JevEmbedSpec.MaxTokens;
        if (truncated && rejectTruncation) throw Limit("Input exceeds 1023 content tokens plus EOS.");
        int content = Math.Min(writer.Total, JevEmbedSpec.MaxTokens - 1); ids[content] = EosId;
        ct.ThrowIfCancellationRequested(); return content + 1;
    }
    private void Ordinary(ReadOnlySpan<char> input, ref TokenWriter writer, BpeWorkspace workspace, ref int normalizedBytes, CancellationToken ct)
    {
        if (input.IsEmpty) return;
        string normalized = input.ToString().Normalize(NormalizationForm.FormC);
        int bytes = Encoding.UTF8.GetByteCount(normalized);
        if (bytes > MaxUtf8Bytes - normalizedBytes) throw Limit("Normalized input exceeds 65,536 UTF-8 bytes.");
        normalizedBytes += bytes;
        Span<Rune> runes = normalized.Length <= 256 ? stackalloc Rune[normalized.Length] : new Rune[normalized.Length];
        int used = 0;
        foreach (var rune in normalized.EnumerateRunes()) runes[used++] = rune;
        runes = runes[..used];
        for (int start = 0; start < runes.Length;)
        {
            ct.ThrowIfCancellationRequested(); int end = QwenPreTokenizer.PieceEnd(runes, start, _categories), count = 0;
            // A merge never crosses a pre-token boundary. A rune occupies at most four bytes.
            workspace.Ensure(Math.Min(bytes, (end - start) * 4));
            for (int i = start; i < end; i++) count += runes[i].EncodeToUtf8(workspace.Bytes.AsSpan(count));
            EncodePiece(workspace, count, ref writer, ct); start = end;
        }
    }
    private void EncodePiece(BpeWorkspace w, int count, ref TokenWriter writer, CancellationToken ct)
    {
        w.Queue.Clear();
        for (int i = 0; i < count; i++) { w.Ids[i] = _byteIds[w.Bytes[i]]; w.Previous[i] = i - 1; w.Next[i] = i == count - 1 ? -1 : i + 1; w.Versions[i] = 0; }
        for (int i = 0; i < count - 1; i++) Enqueue(w, i);
        while (w.Queue.TryDequeue(out var candidate, out _))
        {
            ct.ThrowIfCancellationRequested(); int left = candidate.Left, right = candidate.Right;
            if (w.Versions[left] != candidate.LeftVersion || w.Versions[right] != candidate.RightVersion || w.Next[left] != right || w.Previous[right] != left) continue;
            Merge merge = _merges![Key(w.Ids[left], w.Ids[right])];
            w.Ids[left] = merge.Id; w.Versions[left]++; w.Versions[right]++; w.Previous[right] = -2;
            int after = w.Next[right]; w.Next[left] = after; if (after >= 0) w.Previous[after] = left;
            int previous = w.Previous[left]; if (previous >= 0) Enqueue(w, previous); Enqueue(w, left);
        }
        for (int node = 0; node >= 0 && node < count; node = w.Next[node]) writer.Add(w.Ids[node]);
    }
    private void Enqueue(BpeWorkspace w, int left)
    {
        int right = w.Next[left];
        if (right >= 0 && _merges!.TryGetValue(Key(w.Ids[left], w.Ids[right]), out var merge))
            w.Queue.Enqueue(new(left,right,w.Versions[left],w.Versions[right]), (merge.Rank,left));
    }
    private static ulong Key(int left, int right) => ((ulong)(uint)left << 32) | (uint)right;
    private ref struct TokenWriter
    {
        private readonly Span<int> _destination;
        internal TokenWriter(Span<int> destination) { _destination=destination; Total=0; }
        internal int Total;
        internal void Add(int id) { if (Total < JevEmbedSpec.MaxTokens - 1) _destination[Total] = id; Total++; }
    }
    private sealed class BpeWorkspace
    {
        internal byte[] Bytes = [];
        internal int[] Ids = [], Previous = [], Next = [], Versions = [];
        internal PriorityQueue<Candidate, (int Rank, int Left)> Queue = new();
        internal void Ensure(int bytes)
        {
            if (Bytes.Length >= bytes) return;
            bytes = Math.Min(MaxUtf8Bytes, Math.Max(bytes, Math.Max(32, Bytes.Length * 2)));
            Bytes = new byte[bytes]; Ids = new int[bytes]; Previous = new int[bytes]; Next = new int[bytes]; Versions = new int[bytes];
            // Reuse the queue across pieces. Grow it only for actual merge candidates.
            Queue.EnsureCapacity(Math.Min(8, bytes));
        }
    }
    private static int ValidateUtf16AndCountBytes(string text, CancellationToken ct)
    {
        if (text.Length > MaxUtf8Bytes) throw Limit("Input exceeds the bounded UTF-16/UTF-8 extent.");
        int bytes = 0;
        for (int i = 0; i < text.Length;)
        {
            ct.ThrowIfCancellationRequested(); var status = Rune.DecodeFromUtf16(text.AsSpan(i), out var rune, out int consumed);
            if (status != OperationStatus.Done) throw new ArgumentException("Input contains an unpaired UTF-16 surrogate.", nameof(text));
            bytes = checked(bytes + rune.Utf8SequenceLength); i += consumed;
        }
        return bytes;
    }
    private static EngineException Limit(string text) => new(EngineError.InputLimitExceeded, text, "input");
    public void Dispose() { _merges?.Clear(); _merges = null; }
}
