using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

using var process = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux())
    process.ProcessorAffinity = int.Parse(args[3]);
var weights = new Weights(Path.Combine(args[0], "model.bin"), CancellationToken.None);
var transformer = new Transformer(weights);
var encoder = (float[])typeof(Transformer).GetField("_norm", BindingFlags.Instance | BindingFlags.NonPublic)!
    .GetValue(transformer)!;
var cross = (float[][])typeof(Transformer).GetField("_cross", BindingFlags.Instance | BindingFlags.NonPublic)!
    .GetValue(transformer)!;
Search.Beam[] beams = [new()];
var logits = new float[Weights.Vocabulary];
var output = new List<object>();
Directory.CreateDirectory(args[2]);

string Hash(ReadOnlySpan<float> values) =>
    Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(values)));

foreach (string line in File.ReadLines(args[1]))
{
    using var request = JsonDocument.Parse(line);
    var row = request.RootElement;
    string key = row.GetProperty("key").GetString()!;
    var ids = weights.Tokenizer.Encode(row.GetProperty("text").GetString()!,
        row.GetProperty("target").GetString() == "zh", CancellationToken.None);
    if (!ids.SequenceEqual(row.GetProperty("sourceIds").Deserialize<int[]>()!))
        throw new InvalidDataException($"Source ID mismatch on {key}");
    int[] prefix = row.GetProperty("prefix").Deserialize<int[]>()!;
    int steps = prefix.Length + 1;
    beams[0].Tokens[0] = 2;
    prefix.CopyTo(beams[0].Tokens, 1);
    var start = Stopwatch.GetTimestamp();
    transformer.Encode(ids, CancellationToken.None);
    double encoderMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    string encoderHash = Hash(encoder.AsSpan(0, ids.Length * Weights.Width));
    string[] crossHashes = cross.Select(layer => Hash(layer.AsSpan(0, ids.Length * 2 * Weights.Width))).ToArray();
    var timings = new double[steps];
    var cacheHashes = new string[steps][];
    using var stream = File.Create(Path.Combine(args[2], key + ".f32"));
    for (int step = 0; step < steps; step++)
    {
        start = Stopwatch.GetTimestamp();
        transformer.Step(beams, step, logits, CancellationToken.None);
        timings[step] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        stream.Write(MemoryMarshal.AsBytes(logits.AsSpan()));
        cacheHashes[step] = beams[0].Cache.Select(layer =>
            Hash(layer.AsSpan(0, (step + 1) * 2 * Weights.Width))).ToArray();
    }
    output.Add(new { key, ids, prefix, encoderHash, crossHashes, cacheHashes, encoderMs, timings });
}
File.WriteAllText(Path.Combine(args[2], "probe.json"), JsonSerializer.Serialize(output));
