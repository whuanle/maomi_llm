using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length != 6) throw new ArgumentException("Expected Safetensors root, GGUF root, cache, input directory, model ID and mode.");
using var process = Process.GetCurrentProcess();
if (!OperatingSystem.IsWindows()) throw new PlatformNotSupportedException();
process.ProcessorAffinity = 0x55;
var id = args[4];
var mode = args[5];
var spec = id == "jevembed-kalm-mini" ? JevEmbedSpec.Qwen2 : JevEmbedSpec.Qwen3;
string folder = Path.Combine(args[0], id);
string source = Path.Combine(folder, "model.safetensors");
string packed = Path.Combine(args[2], id + ".int8");
Console.WriteLine("phase,ms,allocated,privateBytes,workingSet,controlled,sha256");
var watch = new Stopwatch();
long before = 0;
void Start()
{
    before = GC.GetTotalAllocatedBytes(true);
    watch.Restart();
}
void Finish(string phase, long controlled = 0, string digest = "")
{
    watch.Stop();
    long allocated = GC.GetTotalAllocatedBytes(true) - before;
    process.Refresh();
    Console.WriteLine($"{phase},{watch.Elapsed.TotalMilliseconds},{allocated},{process.PrivateMemorySize64},{process.WorkingSet64},{controlled},{digest}");
}
if (mode == "components")
{
    var check = new ModelLoader(new() { ExpectedModelSha256 = spec.SourceHash });
    using var scheduler = check.CpuScheduler;
    using var file = new FileStream(source, FileMode.Open, FileAccess.Read, FileShare.Read, 65536, FileOptions.SequentialScan);
    Start();
    check.VerifyModelIntegrity(file);
    Finish("source");
    Start();
    using var weights = new JevInt8File(spec, packed, default);
    Finish("sidecar");
    byte[] raw = File.ReadAllBytes(Path.Combine(folder, "tokenizer.json"));
    if (Convert.ToHexStringLower(SHA256.HashData(raw)) != spec.TokenizerHash) throw new InvalidDataException();
    Start();
    using var tokenizer = new QwenTokenizer(raw, default);
    Finish("tokenizer");
    return;
}
ModelAdapter adapter = mode switch
{
    "fp32" => spec.IsQwen3 ? JevEmbedRuntime.Qwen3Adapter : JevEmbedRuntime.Qwen2Adapter,
    "mapped" or "gguf" => spec.IsQwen3 ? JevEmbedRuntime.CreateQwen3Int8Adapter(packed) : JevEmbedRuntime.CreateQwen2Int8Adapter(packed),
    _ => throw new ArgumentException(mode)
};
if (mode == "gguf") source = Path.Combine(args[1], id, "maomi", "jevembed-f32.gguf");
var loader = new ModelLoader(new() { MaxControlledBytes = 4L << 30, MaxCpuConcurrency = 4,
    CpuKernels = new() { AllowFp32Accumulation = true } }, adapters: new ModelAdapterRegistry(adapter));
using var cpu = loader.CpuScheduler;
const string key = "06b4e01fb57f1cbbc4a88978eb07381e0c382efa0d41588e5c8134ac95e3f51f";
string line = File.ReadLines(Path.Combine(args[3], id + "-doc-0.tsv")).Single(x => x.StartsWith(key + "\t", StringComparison.Ordinal));
string text = Encoding.UTF8.GetString(Convert.FromBase64String(line[(key.Length + 1)..]));
Start();
using (var model = loader.Load(source))
{
    Finish("load", loader.Budget.HighWaterBytes);
    Start();
    using var session = model.CreateJevEmbedSession();
    var result = session.Run(text);
    watch.Stop();
    if (result.Truncated || result.TokenCount != 262) throw new InvalidDataException();
    Finish("first", loader.Budget.HighWaterBytes,
        Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(result.Vector.ToArray().AsSpan()))));
}
if (loader.Budget.ReservedBytes != 0 || cpu.ActiveCompute != 0) throw new InvalidOperationException("Resource leak.");
