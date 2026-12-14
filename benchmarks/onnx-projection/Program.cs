using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Onnx;

if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("ONNX_BENCH_AFFINITY") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
var loader = new ModelLoader(new()
{
    MaxControlledBytes = 384L << 20,
    CpuKernels = new() { AllowFp32Accumulation = true }
});
using var scheduler = loader.CpuScheduler;
if (!loader.Kernels.UsesFp32Fma) throw new NotSupportedException("Requires FP32 FMA.");
using var model = loader.LoadOnnxTokens(args[0]);
Console.WriteLine("case,pair,stream,ms,sha256");
foreach (var (name, batch) in new[] { ("limit", 1), ("retrieval", 24) })
{
    long[] Read(string key) => MemoryMarshal.Cast<byte, long>(
        File.ReadAllBytes(Path.Combine(args[1], $"{name}.{key}")).AsSpan()).ToArray();
    long[] ids = Read("input_ids");
    OnnxTokenInput[] feeds = [new("input_ids", ids), new("attention_mask", Read("attention_mask")),
        new("token_type_ids", Read("token_type_ids"))];
    using var session = model.CreateSession(batch, ids.Length / batch);
    var output = new float[session.Output.Elements];
    var baseline = new float[output.Length];
    PanelExperiment.Enabled = false;
    session.Run(feeds, baseline);
    var hash = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(baseline.AsSpan())));
    for (int pair = -2; pair < 16; pair++)
    for (int run = 0; run < 2; run++)
    {
        PanelExperiment.Enabled = ((pair + run) & 1) != 0;
        long tick = Stopwatch.GetTimestamp();
        session.Run(feeds, output);
        double ms = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
        if (!MemoryMarshal.AsBytes(output.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(baseline.AsSpan())))
            throw new InvalidDataException($"Output mismatch at {name} pair {pair}.");
        if (pair >= 0)
            Console.WriteLine(FormattableString.Invariant($"{name},{pair},{PanelExperiment.Enabled},{ms:F4},{hash}"));
    }
}
