using System.Diagnostics;
using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

internal static class Export
{
    internal static void Run(string models, string directory)
    {
        Directory.CreateDirectory(directory);
        Console.WriteLine("model,loadMs,exportMs,managedBytes,size,sha256,library");
        using var dll = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"));
        var assemblyHash = Convert.ToHexStringLower(SHA256.HashData(dll));
        foreach (var (name, adapter) in new[] {
            ("jevembed-kalm-mini", JevEmbedRuntime.Qwen2Int8Adapter),
            ("jevembed-qwen3-0.6b", JevEmbedRuntime.Qwen3Int8Adapter) })
        {
            var loader = new ModelLoader(new() { MaxControlledBytes = 6L << 30, MaxCpuConcurrency = 4,
                CpuKernels = new() { AllowFp32Accumulation = true } }, adapters: new ModelAdapterRegistry(adapter));
            using var cpu = loader.CpuScheduler;
            string path = Path.Combine(directory, name + ".int8");
            var sw = Stopwatch.StartNew();
            using var model = loader.Load(Path.Combine(models, name, "model.safetensors"));
            double load = sw.Elapsed.TotalMilliseconds;
            long before = GC.GetTotalAllocatedBytes(true);
            sw.Restart();
            JevEmbedRuntime.ExportInt8Weights(model, path);
            double elapsed = sw.Elapsed.TotalMilliseconds;
            long allocated = GC.GetTotalAllocatedBytes(true) - before;
            model.Dispose();
            if (loader.Budget.ReservedBytes != 0 || cpu.ActiveCompute != 0)
                throw new InvalidDataException("Resources still reserved.");
            using var stream = File.OpenRead(path);
            string hash = Convert.ToHexStringLower(SHA256.HashData(stream));
            Console.WriteLine($"{name},{load},{elapsed},{allocated},{stream.Length},{hash},{assemblyHash}");
        }
    }
}
