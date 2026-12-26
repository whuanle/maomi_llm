using System.Runtime.InteropServices;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

if (args.Length != 1) throw new ArgumentException("Pass the Safetensors models directory.");
foreach (var (name, adapter, dim) in new[] {
    ("jevembed-kalm-mini", JevEmbedRuntime.Qwen2Adapter, 896),
    ("jevembed-qwen3-0.6b", JevEmbedRuntime.Qwen3Adapter, 1024) })
{
    var loader = new ModelLoader(new() { MaxControlledBytes = 4L << 30, MaxCpuConcurrency = 4,
        CpuKernels = new() { AllowFp32Accumulation = true } }, adapters: new ModelAdapterRegistry(adapter));
    using var scheduler = loader.CpuScheduler;
    using (var model = loader.Load(Path.Combine(args[0], name, "model.safetensors")))
    using (var session = model.CreateJevEmbedSession())
    {
        string[] texts = ["track a parcel", "退货流程", "🦉 cafe\u0301", "track a parcel"];
        var batch = session.RunBatch(texts);
        if (batch.Count != texts.Length) throw new InvalidDataException("Incomplete batch.");
        for (int i = 0; i < batch.Count; i++)
        {
            var single = session.Run(texts[i]);
            var actual = batch[i];
            if (actual.Truncated || actual.TokenCount != single.TokenCount || actual.Vector.Count != dim ||
                !MemoryMarshal.AsBytes(actual.Vector.ToArray().AsSpan())
                    .SequenceEqual(MemoryMarshal.AsBytes(single.Vector.ToArray().AsSpan())))
                throw new InvalidDataException($"Batch mismatch at row {i}.");
        }
        Console.WriteLine($"PASS {Environment.Version} {name} fp32={loader.Kernels.UsesFp32Fma} rows={batch.Count}");
    }
    if (loader.Budget.ActiveSessions != 0 || loader.Budget.ReservedBytes != 0 || scheduler.ActiveCompute != 0)
        throw new InvalidOperationException("Resource leak.");
}
