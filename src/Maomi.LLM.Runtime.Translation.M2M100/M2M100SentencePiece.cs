using System.Buffers;
using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

/// <summary>SentencePiece for the pinned M2M100 BPE model and its nmt_nfkc character map.</summary>
internal sealed class M2M100SentencePiece
{
    internal const int MaximumInputBytes = 65536;
    internal const int MaximumNormalizedBytes = 262144;
    internal static readonly UTF8Encoding Utf8 = new(false, true);
    private const int PieceCount = 128000;
    private const string TensorName = "maomi.tokenizer.spm";
    private static ReadOnlySpan<byte> SpaceMarker => "▁"u8;
    private readonly Dictionary<string, float> _scores;
    private readonly uint[] _trie;
    private readonly byte[] _outputs;

    internal M2M100SentencePiece(ReadOnlySpan<byte> input, CancellationToken ct)
    {
        _scores = new(PieceCount - 3, StringComparer.Ordinal);
        var model = new ProtoReader(input);
        int pieces = 0;
        bool trainer = false;
        ReadOnlySpan<byte> characterMap = default;

        while (model.TryReadField(out int number, out int wire))
        {
            ct.ThrowIfCancellationRequested();
            switch (number)
            {
                case 1 when wire == 2:
                    ReadPiece(model.ReadBytes(), pieces++);
                    break;
                case 2 when wire == 2 && !trainer:
                    ReadTrainer(model.ReadBytes());
                    trainer = true;
                    break;
                case 3 when wire == 2 && characterMap.IsEmpty:
                    characterMap = ReadNormalizer(model.ReadBytes());
                    break;
                default:
                    throw Invalid("Unexpected or duplicate SentencePiece model field.");
            }
        }

        if (pieces != PieceCount || !trainer || characterMap.Length != 237539 ||
            Convert.ToHexStringLower(SHA256.HashData(characterMap)) != "0942789e0111452f1cc446f70036e26d24458c3c7858c53cc12ca4d87531279b")
            throw Invalid("Unexpected SentencePiece model size or character map.");

        int trieBytes = BinaryPrimitives.ReadInt32LittleEndian(characterMap);
        if (trieBytes < 1024 || trieBytes % 1024 != 0 || trieBytes >= characterMap.Length - 4)
            throw Invalid("Invalid SentencePiece Darts trie size.");

        _trie = new uint[trieBytes / 4];
        for (int index = 0; index < _trie.Length; index++)
        {
            if ((index & 1023) == 0) ct.ThrowIfCancellationRequested();
            _trie[index] = BinaryPrimitives.ReadUInt32LittleEndian(characterMap.Slice(4 + index * 4, 4));
        }
        _outputs = characterMap[(4 + trieBytes)..].ToArray();
    }

    private void ReadPiece(ReadOnlySpan<byte> data, int id)
    {
        if (id >= PieceCount || data.Length > 128)
            throw Invalid("Unexpected SentencePiece entry size or count.");
        var entry = new ProtoReader(data);
        string? piece = null;
        float? score = null;
        ulong? type = null;
        while (entry.TryReadField(out int field, out int wire))
        {
            switch (field)
            {
                case 1 when wire == 2 && piece is null:
                    piece = DecodeUtf8(entry.ReadBytes());
                    break;
                case 2 when wire == 5 && score is null:
                    score = BitConverter.Int32BitsToSingle(unchecked((int)entry.ReadFixed32()));
                    break;
                case 3 when wire == 0 && type is null:
                    type = entry.ReadVarint();
                    break;
                default:
                    throw Invalid("Unexpected or duplicate SentencePiece entry field.");
            }
        }

        if (piece is not { Length: > 0 } || score is not float value || !float.IsFinite(value))
            throw Invalid("SentencePiece entries need a nonempty UTF-8 piece and a finite score.");
        if (id < 3)
        {
            string expected = id switch { 0 => "<unk>", 1 => "<s>", _ => "</s>" };
            if (piece != expected || type != (id == 0 ? 2UL : 3UL))
                throw Invalid("Unexpected SentencePiece unknown or control entry.");
            return;
        }

        if (type.GetValueOrDefault(1) != 1 || piece is "<unk>" or "<s>" or "</s>" || !_scores.TryAdd(piece, value))
            throw Invalid("Unexpected or duplicate SentencePiece normal entry.");
    }

    private static void ReadTrainer(ReadOnlySpan<byte> data)
    {
        if (data.Length > 4096)
            throw Invalid("SentencePiece trainer settings exceed the profile limit.");
        var trainer = new ProtoReader(data);
        Dictionary<int, ulong> settings = [];
        while (trainer.TryReadField(out int field, out int wire))
        {
            if (field is 3 or 4 or 24 or 35 or 40 or 41 or 42 or 43)
            {
                if (wire != 0 || !settings.TryAdd(field, trainer.ReadVarint()))
                    throw Invalid("Invalid or duplicate SentencePiece BPE trainer setting.");
            }
            else
                trainer.Skip(wire);
        }

        if (settings.GetValueOrDefault(3) != 2 || settings.GetValueOrDefault(4) != PieceCount ||
            settings.GetValueOrDefault(24) != 0 || settings.GetValueOrDefault(35) != 0 ||
            settings.GetValueOrDefault(40) != 0 || settings.GetValueOrDefault(41, 1UL) != 1 ||
            settings.GetValueOrDefault(42, 2UL) != 2 || settings.GetValueOrDefault(43, ulong.MaxValue) != ulong.MaxValue)
            throw Invalid("Unsupported SentencePiece BPE trainer settings.");
    }

    private static ReadOnlySpan<byte> ReadNormalizer(ReadOnlySpan<byte> data)
    {
        var normalizer = new ProtoReader(data);
        ReadOnlySpan<byte> map = default;
        bool name = false;
        int flags = 0;
        while (normalizer.TryReadField(out int field, out int wire))
        {
            if (field == 1 && wire == 2 && !name && normalizer.ReadBytes().SequenceEqual("nmt_nfkc"u8))
                name = true;
            else if (field == 2 && wire == 2 && map.IsEmpty)
                map = normalizer.ReadBytes();
            else if (field is >= 3 and <= 5 && wire == 0 && (flags & (1 << field)) == 0 && normalizer.ReadVarint() == 1)
                flags |= 1 << field;
            else
                throw Invalid("Unexpected SentencePiece normalizer field.");
        }
        if (!name || map.IsEmpty)
            throw Invalid("Missing SentencePiece nmt_nfkc character map.");
        return map;
    }

    internal static void ValidateInput(string input, CancellationToken ct)
    {
        ArgumentNullException.ThrowIfNull(input);
        ct.ThrowIfCancellationRequested();
        if (input.Length > MaximumInputBytes)
            throw InputTooLong();
        try
        {
            if (Utf8.GetByteCount(input) > MaximumInputBytes)
                throw InputTooLong();
        }
        catch (EncoderFallbackException error)
        {
            throw new ArgumentException("M2M100 input contains malformed Unicode.", nameof(input), error);
        }
    }

    internal string Normalize(ReadOnlySpan<char> input, int maximumBytes, CancellationToken ct, out int writtenBytes)
    {
        writtenBytes = 0;
        if (input.IsEmpty) return "";
        byte[] source = new byte[Utf8.GetByteCount(input)];
        Utf8.GetBytes(input, source);
        var normalized = new ArrayBufferWriter<byte>(Math.Min(source.Length + 3, MaximumNormalizedBytes));

        // With add_dummy_prefix and remove_extra_whitespaces, marker runs are
        // committed only when a non-marker follows. Trailing literal markers are
        // removed just like escaped ASCII spaces by the SentencePiece normalizer.
        int pendingMarkers = 1;
        bool precedingSpace = true;
        for (int offset = 0; offset < source.Length;)
        {
            ct.ThrowIfCancellationRequested();
            ReadOnlySpan<byte> replacement = NormalizePrefix(source.AsSpan(offset), out int consumed);
            offset += consumed;
            if (precedingSpace)
                while (!replacement.IsEmpty && replacement[0] == (byte)' ')
                    replacement = replacement[1..];
            if (replacement.IsEmpty) continue;
            precedingSpace = replacement[^1] == (byte)' ';

            while (!replacement.IsEmpty)
            {
                int width = ScalarBytes(replacement[0]);
                ReadOnlySpan<byte> scalar = replacement[..width];
                if (scalar[0] == (byte)' ' || scalar.SequenceEqual(SpaceMarker))
                    pendingMarkers++;
                else
                {
                    int added = checked(pendingMarkers * SpaceMarker.Length + width);
                    if (added > maximumBytes - normalized.WrittenCount) throw NormalizedTooLong();
                    Span<byte> destination = normalized.GetSpan(added);
                    for (int marker = 0; marker < pendingMarkers; marker++)
                        SpaceMarker.CopyTo(destination[(marker * SpaceMarker.Length)..]);
                    scalar.CopyTo(destination[(added - width)..]);
                    normalized.Advance(added);
                    pendingMarkers = 0;
                }
                replacement = replacement[width..];
            }
        }
        ct.ThrowIfCancellationRequested();
        writtenBytes = normalized.WrittenCount;
        return Utf8.GetString(normalized.WrittenSpan);
    }

    private ReadOnlySpan<byte> NormalizePrefix(ReadOnlySpan<byte> input, out int consumed)
    {
        uint node = DartsOffset(_trie[0]);
        int matchLength = 0, outputOffset = 0;
        for (int index = 0; index < input.Length; index++)
        {
            node ^= input[index];
            if (node >= _trie.Length) break;
            uint unit = _trie[node];
            if ((unit & 0x800000ff) != input[index]) break;
            node ^= DartsOffset(unit);
            if ((unit & 0x100) == 0) continue;
            if (node >= _trie.Length) throw Invalid("Invalid SentencePiece normalizer leaf.");
            matchLength = index + 1;
            outputOffset = (int)(_trie[node] & 0x7fffffff);
        }
        if (matchLength == 0)
        {
            consumed = ScalarBytes(input[0]);
            return input[..consumed];
        }

        if ((uint)outputOffset >= (uint)_outputs.Length) throw Invalid("Invalid SentencePiece normalizer output offset.");
        ReadOnlySpan<byte> output = _outputs.AsSpan(outputOffset);
        int terminator = output.IndexOf((byte)0);
        if (terminator < 0) throw Invalid("Invalid SentencePiece normalizer output terminator.");
        consumed = matchLength;
        return output[..terminator];
    }

    private static uint DartsOffset(uint unit) => (unit >> 10) << (int)((unit & 0x200) >> 6);
    private static int ScalarBytes(byte head) => head < 0x80 ? 1 : head < 0xe0 ? 2 : head < 0xf0 ? 3 : 4;

    internal void AppendDecodedPiece(string piece, StringBuilder output)
    {
        if (!_scores.ContainsKey(piece))
        {
            output.Append(piece);
            return;
        }
        int start = output.Length == 0 && piece[0] == '▁' ? 1 : 0;
        for (int index = start; index < piece.Length; index++)
            output.Append(piece[index] == '▁' ? ' ' : piece[index]);
    }

    private record struct Symbol(int Start, int End, int Previous, int Next);
    private readonly record struct Merge(int Left, int Right, int End);

    internal void AppendPieces(string normalized, List<string> output, CancellationToken ct, int maximumPieces)
    {
        if (normalized.Length == 0) return;
        var symbols = new Symbol[normalized.Length];
        int count = 0;
        for (int start = 0; start < normalized.Length;)
        {
            ct.ThrowIfCancellationRequested();
            int end = start + (char.IsHighSurrogate(normalized[start]) ? 2 : 1);
            symbols[count] = new(start, end, count - 1, end == normalized.Length ? -1 : count + 1);
            count++;
            start = end;
        }

#if NET8_0
        var scores = _scores.StringKeysFor();
#else
        var scores = _scores.GetAlternateLookup<ReadOnlySpan<char>>();
#endif
        var agenda = new PriorityQueue<Merge, (float NegativeScore, int Left)>();
        for (int i = 1; i < count; i++)
        {
            ct.ThrowIfCancellationRequested();
            Enqueue(i - 1, i);
        }
        while (agenda.TryDequeue(out Merge merge, out _))
        {
            ct.ThrowIfCancellationRequested();
            ref Symbol left = ref symbols[merge.Left];
            ref Symbol right = ref symbols[merge.Right];
            // Merges only extend the left symbol to the right. A stored candidate
            // is current exactly while its adjacency and rightmost boundary hold.
            if (left.Next != merge.Right || right.End != merge.End) continue;
            left.End = right.End;
            left.Next = right.Next;
            if (right.Next >= 0) symbols[right.Next].Previous = merge.Left;
            right.Next = -1;
            right.End = -1;
            Enqueue(left.Previous, merge.Left);
            Enqueue(merge.Left, left.Next);
        }

        for (int i = 0; i >= 0;)
        {
            ct.ThrowIfCancellationRequested();
            int start = symbols[i].Start;
            int end = symbols[i].End;
            i = symbols[i].Next;
            if (!scores.ContainsKey(normalized.AsSpan(start, end - start)))
            {
                while (i >= 0 && !scores.ContainsKey(normalized.AsSpan(symbols[i].Start, symbols[i].End - symbols[i].Start)))
                {
                    ct.ThrowIfCancellationRequested();
                    end = symbols[i].End;
                    i = symbols[i].Next;
                }
            }
            if (output.Count >= maximumPieces) throw SourceTooLong();
            output.Add(normalized[start..end]);
        }

        void Enqueue(int left, int right)
        {
            if (left < 0 || right < 0) return;
            int start = symbols[left].Start, end = symbols[right].End;
            if (scores.TryGetValue(normalized.AsSpan(start, end - start), out float score))
                agenda.Enqueue(new(left, right, end), (-score, left));
        }
    }

    private static string DecodeUtf8(ReadOnlySpan<byte> bytes)
    {
        try { return Utf8.GetString(bytes); }
        catch (DecoderFallbackException) { throw Invalid("Invalid UTF-8 in SentencePiece model."); }
    }

    private static EngineException Invalid(string message) => M2M100Profile.SchemaError(TensorName, message);
    private static EngineException InputTooLong() => new(EngineError.InputLimitExceeded, "M2M100 input exceeds 65536 UTF-8 bytes.", "input");
    internal static EngineException NormalizedTooLong() => new(EngineError.InputLimitExceeded, "Normalized M2M100 input exceeds 262144 UTF-8 bytes.", "input");
    internal static EngineException SourceTooLong() => new(EngineError.InputLimitExceeded, "M2M100 source exceeds 512 tokens including language and EOS.", "input");

    private ref struct ProtoReader(ReadOnlySpan<byte> data)
    {
        private ReadOnlySpan<byte> _remaining = data;

        internal bool TryReadField(out int field, out int wire)
        {
            field = wire = 0;
            if (_remaining.IsEmpty) return false;
            ulong tag = ReadVarint();
            if (tag >> 3 is 0 or > 0x1fffffff) throw Invalid("Invalid SentencePiece protobuf tag.");
            field = (int)(tag >> 3);
            wire = (int)(tag & 7);
            return true;
        }

        internal ulong ReadVarint()
        {
            ulong value = 0;
            for (int shift = 0; shift < 64; shift += 7)
            {
                byte next = Take(1)[0];
                if (shift == 63 && next > 1) break;
                value |= (ulong)(next & 127) << shift;
                if (next < 128) return value;
            }
            throw Invalid("Invalid SentencePiece protobuf varint.");
        }

        internal uint ReadFixed32() => BinaryPrimitives.ReadUInt32LittleEndian(Take(4));

        internal ReadOnlySpan<byte> ReadBytes()
        {
            ulong length = ReadVarint();
            if (length > (ulong)_remaining.Length) throw Invalid("Truncated SentencePiece protobuf bytes.");
            return Take((int)length);
        }

        internal void Skip(int wire)
        {
            switch (wire)
            {
                case 0: ReadVarint(); break;
                case 1: Take(8); break;
                case 2: ReadBytes(); break;
                case 5: Take(4); break;
                default: throw Invalid("Invalid SentencePiece protobuf wire type.");
            }
        }

        private ReadOnlySpan<byte> Take(int length)
        {
            if (length > _remaining.Length) throw Invalid("Truncated SentencePiece protobuf value.");
            ReadOnlySpan<byte> value = _remaining[..length];
            _remaining = _remaining[length..];
            return value;
        }
    }
}
