using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Bert = Maomi.LLM.Embedding.Families.Tests.FamilyHost;
using Enc = Maomi.LLM.Embedding.Community.Tests.FamilyHost;

if (args.Length == 0)
{
    KernelChecks.Run();
    MpNetChecks.Run();
    GraniteChecks.Run();
    return;
}
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("EMBED_CPU_MASK") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
int repeats = int.Parse(Environment.GetEnvironmentVariable("EMBED_TEXT_REPEATS") ?? "1");
if (repeats is < 1 or > 64) throw new ArgumentOutOfRangeException(nameof(repeats));
string sentence = string.Join(' ', Enumerable.Repeat("Fresh apples and sweet pears in a basket.", repeats));
var options = new EngineOptions
{
    MaxControlledBytes = 5L << 30, MaxCpuConcurrency = 1,
    CpuKernels = args.ElementAtOrDefault(1) switch
    {
        "scalar" => new() { Mode = CpuKernelMode.Scalar },
        "nofma" => new() { Mode = CpuKernelMode.Auto, Fma = FmaMode.Disabled },
        "auto" or null => new(),
        _ => throw new ArgumentException("Expected scalar, nofma or auto.")
    }
};
Console.WriteLine("Model,Mode,Fma,Tokens,SessionEstimateBytes,LoadAllocatedBytes,LoadMs,Run1Ms,Run2Ms,Run3Ms,Sha256");
foreach (string id in Bert.Models.Concat(Enc.Models))
{
    if (Bert.Models.Contains(id)) Measure(id, id, Bert.Adapter(id), m => Bert.Sync(m, id));
    else Measure(id, id, Enc.Adapter(id), m => Enc.Sync(m, id));
}
foreach (string precision in new[] { "f32", "f16", "q8_0" })
    Measure("minilm-" + precision, $"minilm-l6-v2/minilm-l6-v2-{precision}.gguf", MiniLmEmbeddingRuntime.Adapter, m => m.CreateMiniLmEmbeddingSession());
Measure("qwen2", "jevembed-kalm-mini/maomi/jevembed-f32.gguf", JevEmbedRuntime.Qwen2Adapter, m => m.CreateJevEmbedSession());
Measure("qwen3", "jevembed-qwen3-0.6b/maomi/jevembed-f32.gguf", JevEmbedRuntime.Qwen3Adapter, m => m.CreateJevEmbedSession());

void Measure(string id, string path, ModelAdapter adapter, Func<LoadedModel, IEmbeddingSession> create)
{
    if (args.Length > 2 && !args.Skip(2).Contains(id)) return;
    string input = sentence;
    var loader = new ModelLoader(options, adapters: new ModelAdapterRegistry(adapter));
    long allocated = GC.GetAllocatedBytesForCurrentThread();
    var timer = Stopwatch.StartNew();
    using (var model = loader.Load(Path.Combine(args[0], path)))
    {
        double load = timer.Elapsed.TotalMilliseconds;
        allocated = GC.GetAllocatedBytesForCurrentThread() - allocated;
        using var session = create(model);
        var first = session.Run(input);
        var timings = new double[3];
        for (int i = 0; i < timings.Length; i++)
        {
            timer.Restart();
            var result = session.Run(input);
            timings[i] = timer.Elapsed.TotalMilliseconds;
            if (!first.Vector.SequenceEqual(result.Vector) || first.TokenCount != result.TokenCount)
                throw new InvalidDataException(id + " output changed across repetitions.");
        }
        var hash = Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(first.Vector.ToArray().AsSpan())));
        Console.WriteLine(FormattableString.Invariant($"{id},{loader.Kernels.Mode},{loader.Kernels.UsesFma},{first.TokenCount},{model.Descriptor.EstimatedSessionWorkspaceBytes},{allocated},{load:F3},{timings[0]:F3},{timings[1]:F3},{timings[2]:F3},{hash}"));
    }
    if (loader.Budget.ReservedBytes != 0) throw new InvalidOperationException(id + " leaked reservations.");
}
