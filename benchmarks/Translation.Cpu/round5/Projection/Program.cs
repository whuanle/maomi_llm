using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Models;

using var process = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) process.ProcessorAffinity = 256;
using var file = File.OpenRead(args[0]);
using var reader = new BinaryReader(file);
var header = reader.ReadBytes(checked((int)reader.ReadInt64()));
using var doc = JsonDocument.Parse(header);
var random = new Random(1226);
var results = new List<object>();
foreach (var tensor in new[] { "decoder.layers.0.fc1", "decoder.layers.0.fc2", "shared" })
{
    var spec = doc.RootElement.GetProperty("model." + tensor + ".weight");
    int width = spec.GetProperty("shape")[1].GetInt32();
    int columns = spec.GetProperty("shape")[0].GetInt32();
    int offset = spec.GetProperty("data_offsets")[0].GetInt32();
    file.Position = 8L + header.Length + offset;
    var packed = new ushort[columns * (width + 1)];
    var tile = new int[4 * width];
    for (int col = 0; col < columns; col += 4)
    {
        file.ReadExactly(MemoryMarshal.AsBytes(tile.AsSpan()));
        if (!CompactDecoderProjection.TryPack(tile, packed.AsSpan(col * (width + 1), 4 * (width + 1)), 4, default))
            throw new InvalidDataException(tensor);
    }
    foreach (int rows in tensor == "shared" ? new[] { 1, 2, 3, 6 } : new[] { 2, 3 })
    {
        var input = new float[width * rows];
        for (int i = 0; i < input.Length; i++) input[i] = random.NextSingle() * 2 - 1;
        var output = new float[columns * rows];
        int repeats = tensor == "shared" ? 1 : 16;
        void Project() => CompactDecoderProjection.ProjectBatch(packed, input, output, rows, width, default);
        Project();
        var times = new double[7];
        for (int i = 0; i < times.Length; i++)
        {
            long start = Stopwatch.GetTimestamp();
            for (int j = 0; j < repeats; j++) Project();
            times[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds / repeats;
        }
        results.Add(new { tensor, rows, times, sha256 = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(output.AsSpan()))) });
    }
}
File.WriteAllText(args[1], JsonSerializer.Serialize(results));
