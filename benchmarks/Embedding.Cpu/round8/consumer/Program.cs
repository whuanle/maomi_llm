using System.Runtime.InteropServices;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

bool noFma = args.Length == 3 && args[2] == "--no-fma";
if (!noFma && args.Length != 2) throw new ArgumentException("Pass the model root and the directory containing round 8 measurements, optionally followed by --no-fma.");
foreach (var (name, adapter, dim) in new[] {
    ("jevembed-kalm-mini", JevEmbedRuntime.Qwen2Adapter, 896),
    ("jevembed-qwen3-0.6b", JevEmbedRuntime.Qwen3Adapter, 1024) })
{
    var loader = new ModelLoader(new() { MaxControlledBytes = 4L << 30, MaxCpuConcurrency = 4,
        CpuKernels = new() { AllowFp32Accumulation = true, Fma = noFma ? FmaMode.Disabled : FmaMode.Required } },
        adapters: new ModelAdapterRegistry(adapter));
    using var scheduler = loader.CpuScheduler;
    if (loader.Kernels.UsesFp32Fma == noFma || loader.Kernels.UsesFma == noFma)
        throw new InvalidOperationException("Unexpected FMA dispatch.");
    using (var model = loader.Load(Path.Combine(args[0], name, "model.safetensors")))
    using (var session = model.CreateJevEmbedSession())
    {
        string prefix = Path.Combine(args[1], $"full-{name}-doc-w4c8-r0-compare");
        // Two warmups precede the documents in the input. Vectors exclude warmups.
        var encoded = File.ReadLines(prefix + ".tsv").Skip(3).First().Split('\t')[1];
        var output = session.Run(Encoding.UTF8.GetString(Convert.FromBase64String(encoded)));
        var expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(prefix + ".bin").AsSpan()).Slice(dim, dim);
        if (output.TokenCount != 393 || output.Truncated || output.Vector.Count != dim)
            throw new InvalidDataException("Unexpected embedding shape.");
        var values = output.Vector.ToArray();
        float error = 0;
        for (int i = 0; i < dim; i++) error = Math.Max(error, Math.Abs(expected[i] - values[i]));
        if (!float.IsFinite(error) || error > 1e-4f) throw new InvalidDataException($"Drift {error:G9}.");
        Console.WriteLine($"{Environment.Version} {name} fp32={loader.Kernels.UsesFp32Fma} maxAbs={error:G9}");
    }
    if (loader.Budget.ActiveSessions != 0 || loader.Budget.ReservedBytes != 0 || scheduler.ActiveCompute != 0)
        throw new InvalidOperationException("Resource leak.");
}
