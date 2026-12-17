using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace Maomi.LLM.Runtime.Models.Translation.QingYi;

// This reader accepts only the pinned TransformerSpec v7 export, never arbitrary CT2 graphs.
internal sealed class Weights
{
    internal const int Width = 768, Hidden = 3072, Vocabulary = 48000, MaxSource = 512, MaxTarget = 160;
    internal readonly Linear Embedding;
    internal readonly Layer[] Encoder, Decoder;
    internal readonly Norm EncoderNorm, DecoderNorm;
    internal readonly Tokenizer Tokenizer;

    internal sealed record Norm(float[] Gamma, float[] Beta);
    internal sealed record Layer(Norm SelfNorm, Linear Qkv, Linear SelfOut,
        Norm FfnNorm, Linear Up, Linear Down, Cross? Cross);
    internal sealed record Cross(Norm Norm, Linear Query, Linear Kv, Linear Output);

    internal Weights(string path, CancellationToken ct)
    {
        if (!BitConverter.IsLittleEndian)
            throw new PlatformNotSupportedException("QingYi requires a little-endian CPU.");
        string directory = Path.GetDirectoryName(Path.GetFullPath(path))!;
        byte[] Read(string file, int size, string hash)
        {
            ct.ThrowIfCancellationRequested();
            using var stream = File.OpenRead(file);
            if (stream.Length != size) throw Invalid(file);
            var bytes = GC.AllocateUninitializedArray<byte>(size);
            using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            for (int offset = 0; offset < size; offset += 1024 * 1024)
            {
                ct.ThrowIfCancellationRequested();
                var chunk = bytes.AsSpan(offset, Math.Min(size - offset, 1024 * 1024));
                stream.ReadExactly(chunk);
                sha.AppendData(chunk);
            }
            if (!sha.GetHashAndReset().AsSpan().SequenceEqual(Convert.FromHexString(hash))) throw Invalid(file);
            return bytes;
        }

        Read(Path.Combine(directory, "config.json"), 222,
            "f58dee050c641f595c14d9b45fca84206ced9d5220bb71ba4b1fc3670db51e14");
        Read(Path.Combine(directory, "shared_vocabulary.json"), 897682,
            "5c51598c7c03b9959f916a798613f1f2871478711e8e2a9cd66ef7430fa25641");
        var spm = Read(Path.Combine(directory, "spm.model"), 1049940,
            "566aedad5a9b2d88596f81169bd4a764fd9e50eb58295fb314a29365ce606403");
        byte[] data = Read(path, 141899552, "27684505978dfa1aa7f2a2dd391e7183111c5a65fb328b561b47b9c966291025");
        Tokenizer = new Tokenizer(spm, ct);

        using var reader = new BinaryReader(new MemoryStream(data, writable: false));
        string Name() => Encoding.UTF8.GetString(reader.ReadBytes(reader.ReadUInt16())).TrimEnd('\0');
        if (reader.ReadUInt32() != 6 || Name() != "TransformerSpec" || reader.ReadUInt32() != 7)
            throw Invalid(path);
        var tensors = new Dictionary<string, (int Offset, byte Type, int Rows, int Columns)>();
        int count = reader.ReadInt32();
        for (int i = 0; i < count; ++i)
        {
            string name = Name();
            int rank = reader.ReadByte();
            int rows = rank >= 1 ? reader.ReadInt32() : 1;
            int columns = rank == 2 ? reader.ReadInt32() : 1;
            byte type = reader.ReadByte();
            int length = reader.ReadInt32();
            tensors.Add(name, ((int)reader.BaseStream.Position, type, rows, columns));
            reader.BaseStream.Position += length;
        }

        float[] Vector(string name, int length)
        {
            var t = tensors[name];
            if (t.Type != 0 || t.Rows != length || t.Columns != 1) throw Invalid(name);
            return MemoryMarshal.Cast<byte, float>(data.AsSpan(t.Offset, length * 4)).ToArray();
        }
        Linear Matrix(string key, int rows, int columns, bool bias = true)
        {
            var t = tensors[key + "/weight"];
            if (t.Type != 1 || t.Rows != rows || t.Columns != columns) throw Invalid(key);
            return new(data.AsMemory(t.Offset, rows * columns), Vector(key + "/weight_scale", rows),
                bias ? Vector(key + "/bias", rows) : new float[rows], columns);
        }
        Norm Normalize(string key) => new(Vector(key + "/layer_norm/gamma", Width), Vector(key + "/layer_norm/beta", Width));
        Layer Block(string key, bool decoder)
        {
            string self = key + "/self_attention", ffn = key + "/ffn", cross = key + "/attention";
            return new(Normalize(self), Matrix(self + "/linear_0", 3 * Width, Width),
                Matrix(self + "/linear_1", Width, Width), Normalize(ffn),
                Matrix(ffn + "/linear_0", Hidden, Width), Matrix(ffn + "/linear_1", Width, Hidden),
                decoder ? new Cross(Normalize(cross), Matrix(cross + "/linear_0", Width, Width),
                    Matrix(cross + "/linear_1", 2 * Width, Width), Matrix(cross + "/linear_2", Width, Width)) : null);
        }
        // Both embeddings and the output projection alias this single matrix.
        Embedding = Matrix("decoder/embeddings", Vocabulary, Width, false);
        Encoder = Enumerable.Range(0, 12).Select(i => Block($"encoder/layer_{i}", false)).ToArray();
        Decoder = Enumerable.Range(0, 2).Select(i => Block($"decoder/layer_{i}", true)).ToArray();
        EncoderNorm = Normalize("encoder");
        DecoderNorm = Normalize("decoder");
    }

    private static EngineException Invalid(string file) =>
        new(EngineError.InvalidModelSchema, "Expected the original QingYi-MT-140M INT8 files at revision 771fd312.", file);
}
