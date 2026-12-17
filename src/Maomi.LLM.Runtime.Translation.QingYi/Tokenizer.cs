using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace Maomi.LLM.Runtime.Models.Translation.QingYi;

// The model embeds a SentencePiece Unigram vocabulary with byte fallback and a compiled NFKC map.
// Read only the fields used by the pinned, hash-verified ModelProto.
internal sealed class Tokenizer
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly Dictionary<(int Node, byte Label), int> _edges = new(120000);
    private readonly List<int> _terminal = new(120000) { -1 };
    private readonly string[] _pieces = new string[Weights.Vocabulary];
    private readonly float[] _scores = new float[Weights.Vocabulary];
    private readonly uint[] _units;
    private readonly byte[] _replacements;
    private readonly float _unknown;

    private ref struct Proto(ReadOnlySpan<byte> source)
    {
        private ReadOnlySpan<byte> _rest = source;
        internal bool More => !_rest.IsEmpty;
        internal int Number()
        {
            int n = 0;
            for (int shift = 0; shift <= 28; shift += 7)
            {
                byte b = _rest[0];
                _rest = _rest[1..];
                n |= (b & 127) << shift;
                if (b < 128) return n;
            }
            throw new InvalidDataException();
        }
        internal ReadOnlySpan<byte> Take(int n)
        {
            var value = _rest[..n];
            _rest = _rest[n..];
            return value;
        }
        internal ReadOnlySpan<byte> Bytes() => Take(Number());
        internal void Skip(int tag)
        {
            switch (tag & 7)
            {
                case 0: Number(); break;
                case 2: Bytes(); break;
                case 5: Take(4); break;
                default: throw new InvalidDataException();
            }
        }
    }

    internal Tokenizer(byte[] model, CancellationToken ct)
    {
        var proto = new Proto(model);
        int id = 0;
        float min = 0;
        byte[] map = [];
        while (proto.More)
        {
            int tag = proto.Number();
            if (tag == 26)
            {
                var norm = new Proto(proto.Bytes());
                while (norm.More)
                {
                    int field = norm.Number();
                    if (field == 18) map = norm.Bytes().ToArray();
                    else norm.Skip(field);
                }
            }
            else if (tag == 10)
            {
                if ((id & 1023) == 0) ct.ThrowIfCancellationRequested();
                var piece = new Proto(proto.Bytes());
                int type = 1;
                ReadOnlySpan<byte> text = default;
                while (piece.More)
                {
                    int field = piece.Number();
                    switch (field)
                    {
                        case 10: text = piece.Bytes(); break;
                        case 21: _scores[id] = BinaryPrimitives.ReadSingleLittleEndian(piece.Take(4)); break;
                        case 24: type = piece.Number(); break;
                        default: piece.Skip(field); break;
                    }
                }
                _pieces[id] = Utf8.GetString(text);
                if (type is 1 or 4)
                {
                    min = Math.Min(min, _scores[id]);
                    int node = 0;
                    foreach (byte label in text)
                    {
                        if (!_edges.TryGetValue((node, label), out int next))
                        {
                            next = _terminal.Count;
                            _edges.Add((node, label), next);
                            _terminal.Add(-1);
                        }
                        node = next;
                    }
                    _terminal[node] = id;
                }
                id++;
            }
            else proto.Skip(tag);
        }
        _unknown = min - 10;
        int size = BinaryPrimitives.ReadInt32LittleEndian(map);
        _units = MemoryMarshal.Cast<byte, uint>(map.AsSpan(4, size)).ToArray();
        _replacements = map[(4 + size)..];
    }

    private static int Offset(uint unit) => (int)((unit >> 10) << (int)((unit & 0x200) >> 6));

    private byte[] Normalize(string input, CancellationToken ct)
    {
        if (input.Length > 65536 || Utf8.GetByteCount(input) > 65536) throw TooLong();
        var raw = Utf8.GetBytes(input);
        var output = new List<byte>(raw.Length + 3);
        bool space = true;
        for (int i = 0; i < raw.Length;)
        {
            ct.ThrowIfCancellationRequested();
            int node = Offset(_units[0]), end = i, value = -1;
            for (int j = i; j < raw.Length; j++)
            {
                node ^= raw[j];
                if ((uint)node >= _units.Length) break;
                uint u = _units[node];
                if ((u & 0x800000ff) != raw[j]) break;
                node ^= Offset(u);
                if ((u & 256) != 0)
                {
                    end = j + 1;
                    value = (int)(_units[node] & 0x7fffffff);
                }
            }
            ReadOnlySpan<byte> segment;
            if (value >= 0)
            {
                segment = _replacements.AsSpan(value, Array.IndexOf(_replacements, (byte)0, value) - value);
                i = end;
            }
            else
            {
                int n = ScalarLength(raw[i]);
                segment = raw.AsSpan(i, n);
                i += n;
            }
            foreach (byte b in segment)
            {
                if (b == 32) { space = true; continue; }
                if (space)
                {
                    output.AddRange("▁"u8);
                    space = false;
                }
                output.Add(b);
            }
            if (output.Count > 65536) throw TooLong();
        }
        return output.ToArray();
    }

    private static int ScalarLength(byte b) => b < 128 ? 1 : b < 224 ? 2 : b < 240 ? 3 : 4;

    internal int[] Encode(string text, bool toChinese, CancellationToken ct)
    {
        byte[] data = Normalize(text, ct);
        if (data.Length == 0) throw new ArgumentException("Input must contain text.", nameof(text));
        var scores = new float[data.Length + 1];
        Array.Fill(scores, float.NegativeInfinity);
        scores[0] = 0;
        var path = new (int Start, int Id)[scores.Length];
        for (int i = 0; i < data.Length; i += ScalarLength(data[i]))
        {
            ct.ThrowIfCancellationRequested();
            int node = 0, single = i + ScalarLength(data[i]);
            bool matched = false;
            for (int j = i; j < data.Length && _edges.TryGetValue((node, data[j]), out node); j++)
            {
                int id = _terminal[node];
                if (id < 0) continue;
                matched |= j + 1 == single;
                float score = scores[i] + _scores[id];
                if (score <= scores[j + 1]) continue;
                scores[j + 1] = score;
                path[j + 1] = (i, id);
            }
            if (!matched && scores[i] + _unknown > scores[single])
            {
                scores[single] = scores[i] + _unknown;
                path[single] = (i, -1);
            }
        }

        // Insert the direction after tokenization. Encoding the tag as text adds a leading space.
        var ids = new List<int> { 3 };
        for (int i = data.Length; i > 0;)
        {
            var (start, id) = path[i];
            if (id >= 0) ids.Add(id);
            else for (int j = i - 1; j >= start; j--) ids.Add(6 + data[j]);
            if (ids.Count >= Weights.MaxSource) throw TooLong();
            i = start;
        }
        ids.Add(toChinese ? 5 : 4);
        ids.Reverse();
        return ids.ToArray();
    }

    internal string Decode(ReadOnlySpan<int> ids)
    {
        var result = new StringBuilder();
        for (int i = 0; i < ids.Length; i++)
        {
            int id = ids[i];
            if (id is >= 6 and < 262)
            {
                int start = i;
                while (i + 1 < ids.Length && ids[i + 1] is >= 6 and < 262) i++;
                var bytes = new byte[i - start + 1];
                for (int j = 0; j < bytes.Length; j++) bytes[j] = (byte)(ids[start + j] - 6);
                result.Append(Encoding.UTF8.GetString(bytes));
            }
            else if (id == 1) result.Append(" ⁇ ");
            else if (id >= 4) result.Append(_pieces[id].Replace('▁', ' '));
        }
        return result.ToString().Trim();
    }

    private static EngineException TooLong() => new(EngineError.InputLimitExceeded,
        "Split the input into shorter sentences (512 tokens including direction and EOS).", "input");
}
