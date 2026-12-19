using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Text;

namespace Maomi.LLM.Runtime.Onnx;

// Only the wire types needed by the supported inference subset. Embedded messages
// and raw tensors are slices of a private immutable model image.
internal sealed class Proto
{
    private static readonly UTF8Encoding Utf8 = new(false, true);
    private readonly List<Field> _fields = [];
    internal readonly record struct Field(int Id, int Wire, long Scalar, ReadOnlyMemory<byte> Data);

    internal Proto(ReadOnlyMemory<byte> data, int limit = 64)
    {
        int pos = 0;
        while (pos < data.Length)
        {
            if (_fields.Count >= limit) throw new InvalidDataException("Too many protobuf fields.");
            ulong key = Varint(data.Span, ref pos);
            if (key < 8 || key > uint.MaxValue) throw new InvalidDataException("Invalid protobuf field number.");
            int wire = (int)(key & 7), id = (int)(key >> 3);
            if (wire == 0)
            {
                _fields.Add(new(id, wire, unchecked((long)Varint(data.Span, ref pos)), default));
                continue;
            }
            int length = wire switch
            {
                1 => 8, 2 => checked((int)Varint(data.Span, ref pos)), 5 => 4,
                _ => throw new InvalidDataException("Unsupported protobuf wire type.")
            };
            if (length > data.Length - pos) throw new InvalidDataException("Truncated protobuf field.");
            _fields.Add(new(id, wire, 0, data.Slice(pos, length)));
            pos += length;
        }
    }

    private static ulong Varint(ReadOnlySpan<byte> data, ref int pos)
    {
        ulong result = 0;
        for (int shift = 0; shift <= 63; shift += 7)
        {
            if (pos >= data.Length) throw new InvalidDataException("Truncated varint.");
            byte b = data[pos++];
            if (shift == 63 && b > 1) throw new InvalidDataException("Invalid varint.");
            result |= (ulong)(b & 127) << shift;
            if (b < 128) return result;
        }
        throw new InvalidDataException("Varint overflow.");
    }

    internal void Only(params ReadOnlySpan<int> ids)
    {
        foreach (var f in _fields)
            if (!ids.Contains(f.Id)) throw new NotSupportedException($"Unsupported ONNX field {f.Id}.");
    }

    internal bool Has(int id) => _fields.Exists(f => f.Id == id);

    private Field One(int id, int wire)
    {
        Field result = default;
        foreach (var f in _fields)
        {
            if (f.Id != id) continue;
            if (f.Wire != wire || result.Id != 0) throw new InvalidDataException($"Malformed singular field {id}.");
            result = f;
        }
        if (result.Id == 0) throw new InvalidDataException($"Missing field {id}.");
        return result;
    }

    internal ReadOnlyMemory<byte> Bytes(int id) => One(id, 2).Data;
    internal long Int(int id) => One(id, 0).Scalar;
    internal float Float(int id) => BinaryPrimitives.ReadSingleLittleEndian(One(id, 5).Data.Span);
    internal float[] Floats(int id, int limit = 5)
    {
        var result = new List<float>();
        foreach (var f in _fields)
        {
            if (f.Id != id) continue;
            if (f.Wire == 5) result.Add(BinaryPrimitives.ReadSingleLittleEndian(f.Data.Span));
            else if (f.Wire == 2 && f.Data.Length % sizeof(float) == 0)
            {
                var values = MemoryMarshal.Cast<byte, float>(f.Data.Span);
                foreach (float value in values) result.Add(value);
            }
            else throw new InvalidDataException("Malformed repeated float.");
            if (result.Count > limit) throw new InvalidDataException("ONNX float list exceeds limit.");
        }
        return result.ToArray();
    }

    internal static string Decode(ReadOnlyMemory<byte> data)
        => data.Length <= 1024 ? Utf8.GetString(data.Span) : throw new InvalidDataException("ONNX name too long.");

    internal string Text(int id) => Decode(Bytes(id));
    internal IEnumerable<ReadOnlyMemory<byte>> Many(int id)
    {
        foreach (var f in _fields)
        {
            if (f.Id != id) continue;
            if (f.Wire != 2) throw new InvalidDataException("Expected length-delimited field.");
            yield return f.Data;
        }
    }

    internal long[] Integers(int id, int limit = 5)
    {
        var result = new List<long>();
        void Add(long value)
        {
            if (result.Count >= limit) throw new InvalidDataException("ONNX integer list exceeds limit.");
            result.Add(value);
        }
        foreach (var f in _fields)
        {
            if (f.Id != id) continue;
            if (f.Wire == 0) Add(f.Scalar);
            else if (f.Wire == 2)
            {
                int pos = 0;
                while (pos < f.Data.Length) Add(unchecked((long)Varint(f.Data.Span, ref pos)));
            }
            else throw new InvalidDataException("Malformed repeated integer.");
        }
        return result.ToArray();
    }
}
