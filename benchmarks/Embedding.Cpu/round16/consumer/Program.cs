using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

if (args.Length != 5) throw new ArgumentException("Expected model root, model ID, input directory, cache and mode.");
var name = args[1];
var path = Path.Combine(args[3], name + ".int8");
var registry = args[4] switch
{
    "base" => new ModelAdapterRegistry(JevEmbedRuntime.Qwen2Int8Adapter, JevEmbedRuntime.Qwen3Int8Adapter),
    "mapped" => new ModelAdapterRegistry(JevEmbedRuntime.CreateQwen2Int8Adapter(path), JevEmbedRuntime.CreateQwen3Int8Adapter(path)),
    _ => throw new ArgumentException("Expected base or mapped.")
};
var loader = new ModelLoader(new() { MaxControlledBytes = 4L << 30, MaxCpuConcurrency = 2,
    CpuKernels = new() { AllowFp32Accumulation = true } }, adapters: registry);
using var cpu = loader.CpuScheduler;
try
{
    using var model = loader.Load(Path.Combine(args[0], name, "model.safetensors"));
    using var session = model.CreateJevEmbedSession();
    const string key = "06b4e01fb57f1cbbc4a88978eb07381e0c382efa0d41588e5c8134ac95e3f51f";
    string line = File.ReadLines(Path.Combine(args[2], name + "-doc-0.tsv"))
        .Single(s => s.StartsWith(key + "\t", StringComparison.Ordinal));
    var text = Encoding.UTF8.GetString(Convert.FromBase64String(line[(key.Length + 1)..]));
    string Encode()
    {
        var result = session.Run(text);
        if (result.Truncated || result.TokenCount != 262) throw new InvalidDataException("Unexpected input.");
        return Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(result.Vector.ToArray().AsSpan()))).ToLowerInvariant();
    }
    string digest = Encode();
    using var process = Process.GetCurrentProcess();
    Console.WriteLine($"READY {Environment.Version.Major} {digest} {process.PrivateMemorySize64} {process.WorkingSet64}");
    if (Console.ReadLine() != "resume" || Encode() != digest) throw new InvalidDataException("Reused session drift.");
}
catch (EngineException e) when (e.Code == EngineError.UnsupportedInstructionSet && Environment.Version.Major < 10)
{
    Console.WriteLine($"REJECT {Environment.Version.Major}");
}
if (cpu.ActiveCompute != 0 || loader.Budget.ActiveSessions != 0 || loader.Budget.ReservedBytes != 0)
    throw new InvalidOperationException("Resources still reserved.");
Console.WriteLine("CLOSED");
