using System.Buffers.Binary;
using System.Text;
using System.Text.Json;

internal static class Program
{
    private const int ModelBytes = 21280;
    private const int EmbOffset = 16;
    private const int W1Offset = 16400;
    private const int B1Offset = 20496;
    private const int W2Offset = 20752;
    private const int B2Offset = 21008;
    private const int LutOffset = 21024;
    private const ulong MaxHeaderEntries = 1_000_000;

    private readonly record struct Header(uint Version, ulong Tensors, ulong Metadata);
    private sealed record Result(int[] State, int[] Logits, int[] Scores);

    public static int Main(string[] args)
    {
        try
        {
            switch (args)
            {
                case ["self-test"]:
                    SelfTest();
                    return 0;
                case ["inspect-header", var path]:
                    using (var file = File.OpenRead(path))
                    {
                        Span<byte> bytes = stackalloc byte[24];
                        file.ReadExactly(bytes);
                        var header = ParseHeader(bytes);
                        Console.WriteLine($"GGUF header OK version={header.Version} tensors={header.Tensors} metadata={header.Metadata} mode=header-only");
                    }
                    return 0;
                case ["verify-jev", var modelPath, var vectorsPath]:
                    VerifyJev(modelPath, vectorsPath);
                    return 0;
                default:
                    Console.Error.WriteLine("Usage: self-test | inspect-header <file> | verify-jev <model.bin> <vectors.json>");
                    return 2;
            }
        }
        catch (Exception error) when (error is IOException or InvalidDataException or JsonException or
                                      ArgumentException or OverflowException)
        {
            Console.Error.WriteLine($"ERROR: {error.Message}");
            return 1;
        }
    }

    private static Header ParseHeader(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length < 24)
            throw new InvalidDataException("Truncated GGUF header");
        if (!bytes[..4].SequenceEqual("GGUF"u8))
            throw new InvalidDataException("Expected little-endian GGUF magic");
        uint version = BinaryPrimitives.ReadUInt32LittleEndian(bytes[4..8]);
        if (version != 3)
            throw new InvalidDataException("Only GGUF version 3 is supported by this probe");
        ulong tensors = BinaryPrimitives.ReadUInt64LittleEndian(bytes[8..16]);
        ulong metadata = BinaryPrimitives.ReadUInt64LittleEndian(bytes[16..24]);
        if (tensors > MaxHeaderEntries || metadata > MaxHeaderEntries)
            throw new InvalidDataException("Header entry count exceeds probe limit");
        return new Header(version, tensors, metadata);
    }

    private static byte[] GoodHeader()
    {
        var bytes = new byte[24];
        "GGUF"u8.CopyTo(bytes);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4, 4), 3);
        return bytes;
    }

    private static void ExpectInvalid(byte[] bytes, string name)
    {
        try { _ = ParseHeader(bytes); }
        catch (InvalidDataException) { return; }
        throw new InvalidDataException($"Self-test did not reject: {name}");
    }

    private static void SelfTest()
    {
        var header = ParseHeader(GoodHeader());
        if (header != new Header(3, 0, 0))
            throw new InvalidDataException("Valid header parsed incorrectly");
        ExpectInvalid(new byte[23], "truncated");
        var bad = GoodHeader();
        bad[0] = 0;
        ExpectInvalid(bad, "magic");
        bad = GoodHeader();
        BinaryPrimitives.WriteUInt32LittleEndian(bad.AsSpan(4, 4), 2);
        ExpectInvalid(bad, "version");
        bad = GoodHeader();
        BinaryPrimitives.WriteUInt64LittleEndian(bad.AsSpan(8, 8), MaxHeaderEntries + 1);
        ExpectInvalid(bad, "tensor count");
        bad = GoodHeader();
        BinaryPrimitives.WriteUInt64LittleEndian(bad.AsSpan(16, 8), MaxHeaderEntries + 1);
        ExpectInvalid(bad, "metadata count");
        bad = GoodHeader();
        "FUGG"u8.CopyTo(bad);
        ExpectInvalid(bad, "big-endian magic");
        Console.WriteLine("Header self-test: 7/7 PASS");
    }

    private static int ReadI32(byte[] bytes, int offset) =>
        BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(offset, 4));

    private static int[] Embed(byte[] weights, string name)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(name);
        int length = Math.Min(64, bytes.Length);
        int nul = Array.IndexOf(bytes, (byte)0, 0, length);
        if (nul >= 0) length = nul;
        var sum = new int[16];
        for (int i = 0; i + 2 < length; i++)
        {
            uint hash = 2166136261;
            for (int j = 0; j < 3; j++)
                hash = unchecked((hash ^ bytes[i + j]) * 16777619u);
            int slot = (int)(hash & 1023u);
            for (int j = 0; j < 16; j++)
                sum[j] += unchecked((sbyte)weights[EmbOffset + slot * 16 + j]);
        }
        for (int j = 0; j < 16; j++)
            sum[j] = Math.Clamp(sum[j] >> weights[12], -128, 127);
        return sum;
    }

    private static Result Forward(byte[] weights, int[] x, int[] state)
    {
        var input = new int[64];
        x.CopyTo(input, 0);
        state.CopyTo(input, 32);
        var hidden = new int[64];
        for (int row = 0; row < 64; row++)
        {
            int acc = ReadI32(weights, B1Offset + row * 4);
            for (int i = 0; i < 64; i++)
                acc = unchecked(acc + input[i] * unchecked((sbyte)weights[W1Offset + row * 64 + i]));
            hidden[row] = Math.Clamp(acc >> weights[8], 0, 127);
        }
        var logits = new int[4];
        var scores = new int[4];
        for (int row = 0; row < 4; row++)
        {
            int acc = ReadI32(weights, B2Offset + row * 4);
            for (int i = 0; i < 64; i++)
                acc = unchecked(acc + hidden[i] * unchecked((sbyte)weights[W2Offset + row * 64 + i]));
            logits[row] = Math.Clamp(acc >> weights[9], -128, 127);
            scores[row] = weights[LutOffset + logits[row] + 128];
        }
        return new Result(hidden[..32], logits, scores);
    }

    private static int[] ReadArray(JsonElement row, string name, int count, int min, int max)
    {
        if (row.ValueKind != JsonValueKind.Object)
            throw new InvalidDataException("Invalid fixture row: expected object");
        if (!row.TryGetProperty(name, out var value) ||
            value.ValueKind != JsonValueKind.Array || value.GetArrayLength() != count)
            throw new InvalidDataException($"Invalid fixture array: {name}");
        var result = new int[count];
        int index = 0;
        foreach (var item in value.EnumerateArray())
        {
            if (item.ValueKind != JsonValueKind.Number ||
                !item.TryGetInt32(out int number) || number < min || number > max)
                throw new InvalidDataException($"Invalid fixture value: {name}");
            result[index++] = number;
        }
        return result;
    }

    private static void Equal(int[] actual, int[] expected, int row, string name)
    {
        if (!actual.AsSpan().SequenceEqual(expected))
            throw new InvalidDataException($"Vector {row} mismatch in {name}");
    }

    private static void VerifyJev(string modelPath, string vectorsPath)
    {
        if (new FileInfo(modelPath).Length != ModelBytes)
            throw new InvalidDataException("JEV model must contain exactly 21280 bytes");
        byte[] weights = File.ReadAllBytes(modelPath);
        if (ReadI32(weights, 0) != 0x4A455631 ||
            weights[8] > 30 || weights[9] > 30 || weights[12] > 30)
            throw new InvalidDataException("Invalid JEV metadata");
        if (new FileInfo(vectorsPath).Length > 8 * 1024 * 1024)
            throw new InvalidDataException("Fixture file exceeds 8 MiB probe limit");
        using var document = JsonDocument.Parse(File.ReadAllBytes(vectorsPath),
            new JsonDocumentOptions { MaxDepth = 16 });
        var root = document.RootElement;
        if (root.ValueKind != JsonValueKind.Array || root.GetArrayLength() != 500)
            throw new InvalidDataException("Expected exactly 500 fixture vectors");
        int rowIndex = 0;
        foreach (var row in root.EnumerateArray())
        {
            var x = ReadArray(row, "x", 32, -128, 127);
            var state = ReadArray(row, "h", 32, -128, 127);
            if (!row.TryGetProperty("name", out var nameValue) ||
                nameValue.ValueKind != JsonValueKind.String)
                throw new InvalidDataException("Missing fixture name");
            string name = nameValue.GetString()!;
            Equal(Embed(weights, name), x[16..32], rowIndex, "embedding");
            var result = Forward(weights, x, state);
            Equal(result.State, ReadArray(row, "h_next", 32, 0, 127), rowIndex, "state");
            Equal(result.Logits, ReadArray(row, "logit", 4, -128, 127), rowIndex, "logits");
            Equal(result.Scores, ReadArray(row, "scores", 4, 0, 255), rowIndex, "scores");
            rowIndex++;
        }
        Console.WriteLine($"JEV parity: {rowIndex}/500 PASS (embedding/state/logits/scores)");
    }
}
