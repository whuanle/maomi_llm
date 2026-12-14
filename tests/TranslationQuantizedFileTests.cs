using System.Runtime.InteropServices;
using System.Text;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Jev.JevOS;
using Maomi.LLM.Runtime.Models.Translation;

static partial class Suite
{
    // Verify every block of the selected encoding in a real export without materializing a whole matrix.
    internal static void CheckQuantizedWeights(string file, uint type)
    {
        var kernels = CpuKernelDispatch.Prepare();
        if (kernels.Mode != CpuKernelMode.Avx2 || !kernels.UsesFma)
            throw new PlatformNotSupportedException("The quantized comparison needs AVX2 and FMA.");
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        var loader = Loader();
        using var cpu = loader.CpuScheduler;
        var valid = loader.Inspect(file);
        Check.True(valid.ValidatedProfile != null, "validated GGUF");
        string format = type switch { 8 => "Q8_0", 12 => "Q4_K", 14 => "Q6_K", _ => throw new ArgumentOutOfRangeException(nameof(type)) };
        var doc = valid.Document!;
        using var source = File.OpenRead(file);
        int matrices = 0;
        long values = 0;
        var rng = new Random(2412);
        Span<float> actual = stackalloc float[4], expected = stackalloc float[4];
        var buffer = new byte[4 * JevOsQuant.RowBytes(type, 6144) + 1];
        var reference = new float[4 * 6144];
        var panel = new float[4 * 6144];
        foreach (var tensor in doc.Tensors.Where(t => t.Type == type))
        {
            int width = checked((int)tensor.Dimensions[0]), columns = checked((int)tensor.Dimensions[1]);
            int bytes = JevOsQuant.RowBytes(type, width);
            Check.True(columns >= 4 && (ulong)(bytes * (long)columns) == tensor.ByteLength, "quantized matrix extent");
            var x = new float[width];
            for (int j = 0; j < width; j++) x[j] = rng.NextSingle() - 0.5f;
            var packed = buffer.AsSpan(1, bytes * 4);
            var decoded = reference.AsSpan(0, width * 4);
            var block = panel.AsSpan(0, width * 4);
            long start = checked((long)(doc.DataOffset + tensor.RelativeOffset));
            source.Position = start;
            for (int c = 0; c < columns; c += 4)
            {
                if (columns - c < 4) source.Position = start + (long)(columns - 4) * bytes;
                source.ReadExactly(packed);
                JevOsQuant.Decode(scalar, type, packed, decoded, default);
                if (type == 14) TranslationQ6.Decode(packed, block, default);
                else if (type == 12) TranslationQ4.Decode(packed, block, default);
                else JevOsQ8.Decode(kernels, packed, block, default);
                if (!MemoryMarshal.AsBytes(decoded).SequenceEqual(MemoryMarshal.AsBytes(block)))
                    throw new InvalidDataException($"Decoded weight mismatch at {tensor.Name}/{c}.");
                if (type == 14) TranslationQ6.Project(packed, x, actual, default);
                else if (type == 12) TranslationQ4.Project(packed, x, actual, default);
                else Check.True(JevOsQ8.TrySingle(kernels, packed, x, actual, 4, default), "Q8_0 dispatch");
                if (!MappedLinear.TryFloat32(kernels, MemoryMarshal.AsBytes(decoded), x, expected, 1) ||
                    !MemoryMarshal.AsBytes(expected).SequenceEqual(MemoryMarshal.AsBytes(actual)))
                    throw new InvalidDataException($"Projection mismatch at {tensor.Name}/{c}.");
            }
            matrices++;
            values += (long)width * columns;
        }
        Check.True(matrices > 0 && loader.Budget.ReservedBytes == 0, "quantized matrices and budget");
        Console.WriteLine($"PASS {matrices} {format} matrices, {values} weights, exact decoding and dot products.");
    }

    internal static void CheckQuantizedFile(string file, string architecture)
    {
        var loader = Loader();
        using var cpu = loader.CpuScheduler;
        var valid = loader.Inspect(file);
        Check.True(valid.ValidatedProfile != null && valid.Document!.Tensors.Any(t => t.Type is 8 or 12 or 14), "valid quantized file");
        var doc = valid.Document!;
        var header = new byte[checked((int)doc.DataOffset)];
        using var original = File.OpenRead(file);
        original.ReadExactly(header);
        string fixture = Path.GetTempFileName();
        try
        {
            // IndexTranslate hashes the complete file even during inspection.
            if (architecture == "maomiindextranslate")
            {
                using var copy = File.OpenWrite(fixture);
                original.Position = 0;
                original.CopyTo(copy);
            }
            else using (var sparse = File.OpenWrite(fixture))
            {
                sparse.SetLength(original.Length);
                sparse.Write(header);
                foreach (var t in doc.Tensors.Where(t => t.Name.StartsWith("maomi.", StringComparison.Ordinal)))
                {
                    original.Position = sparse.Position = (long)(doc.DataOffset + t.RelativeOffset);
                    var bytes = new byte[checked((int)t.ByteLength!.Value)];
                    original.ReadExactly(bytes);
                    sparse.Write(bytes);
                }
            }
            Check.True(loader.Inspect(fixture).ValidatedProfile?.ProfileName == valid.ValidatedProfile!.ProfileName, "GGUF fixture");
            void Reject(long at, string label, byte mask = 1)
            {
                void Flip()
                {
                    using var data = File.Open(fixture, FileMode.Open, FileAccess.ReadWrite);
                    data.Position = at;
                    int value = data.ReadByte();
                    Check.True(value >= 0, label);
                    data.Position = at;
                    data.WriteByte((byte)(value ^ mask));
                }
                Flip();
                var invalid = loader.Inspect(fixture);
                Check.True(invalid.ValidatedProfile is null && invalid.Capability.Issues.Count > 0, label);
                Check.Equal(0L, loader.Budget.ReservedBytes, "inspection rollback");
                Flip();
            }
            int Field(string name, int extra)
            {
                var key = Encoding.UTF8.GetBytes(name);
                int at = header.AsSpan().IndexOf(key);
                Check.True(at >= 0, "metadata key");
                return at + key.Length + sizeof(uint) + extra;
            }
            Reject(Field(architecture + ".encoding", 8), "encoding");
            Reject(Field(architecture + ".source_manifest", 8), "source manifest");
            Reject(Field(architecture + ".config", 8), "config");
            Reject(Field("general.quantization_version", 0), "quantization version");
            var aux = doc.Tensors.First(t => t.Name.StartsWith("maomi.prompt", StringComparison.Ordinal));
            Reject((long)(doc.DataOffset + aux.RelativeOffset), "corrupt prompt bytes");
            var matrix = doc.Tensors.Single(t => t.Name.EndsWith("embed_tokens.weight", StringComparison.Ordinal));
            long shapeAt = (long)matrix.DirectoryOffset + 8 + Encoding.UTF8.GetByteCount(matrix.Name) + 4;
            Reject(shapeAt, "wrong width");
            // Q6_K -> Q4_K leaves an unused gap, so a range check alone cannot reject the substitution.
            if (matrix.Type == 14) Reject(shapeAt + 16, "unprotected vocabulary", mask: 2);
            if (architecture == "maomiindextranslate")
                Reject((long)(doc.DataOffset + matrix.RelativeOffset), "corrupt weight bytes");
            Check.True(loader.Inspect(fixture).ValidatedProfile?.ProfileName == valid.ValidatedProfile!.ProfileName, "restored fixture");
        }
        finally { File.Delete(fixture); }
        Console.WriteLine("PASS GGUF schema, version, auxiliary integrity and rollback");
    }
}
