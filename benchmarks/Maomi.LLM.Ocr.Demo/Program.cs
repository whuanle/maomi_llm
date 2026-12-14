using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr.Oxr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV3;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;

int permits = 1;
if (args.Length is not (7 or 8) ||
    (args.Length == 8 && (args[0] != "oxr" || !int.TryParse(args[7], out permits) || permits is < 1 or > 64)) ||
    args[3] is not ("auto" or "scalar") ||
    !int.TryParse(args[4], out int workers) || workers is < 1 or > 2 ||
    !int.TryParse(args[5], out int rounds) || rounds is < 1 or > 100 ||
    (args[0] == "oxr" && (workers != 1 || rounds != 1)))
{
    Console.Error.WriteLine("Maomi.LLM.Ocr.Demo <v3-en|v3-zh|v4|v5|oxr> MODEL FIXTURES <auto|scalar> WORKERS ROUNDS OUTPUT.json [OXR_CPU_PERMITS] (OXR: 1 1)");
    return 2;
}
string family = args[0], path = Path.GetFullPath(args[1]);
bool pages = family == "oxr";
string profile = family switch
{
    "v3-en" => "maomi.ppocrv3.rec.en.f32.v1",
    "v3-zh" => "maomi.ppocrv3.rec.zh.f32.v1",
    "v4" => "maomi.ppocrv4.rec.f32.v1",
    "v5" => "maomi.ppocrv5.mobile.rec.f32.v1",
    "oxr" => OxrRuntime.Profile,
    _ => throw new ArgumentException(family)
};
var pictures = Picture.Read(args[2], pages);
var started = DateTimeOffset.UtcNow;
using var process = Process.GetCurrentProcess();
var loader = new ModelLoader(new()
{
    MaxControlledBytes = 8L << 30, MaxCpuConcurrency = pages ? permits : workers,
    CpuKernels = new() { Mode = args[3] == "auto" ? CpuKernelMode.Auto : CpuKernelMode.Scalar }
}, adapters: new ModelAdapterRegistry(PpOcrV3Runtime.Adapter, PpOcrV4Runtime.Adapter, PpOcrV5Runtime.Adapter, OxrRuntime.Adapter));
using var scheduler = loader.CpuScheduler;
var samples = new Sample[pictures.Length * rounds];
Sample[] startup = pages ? [] : new Sample[workers + 1];
double loadMs, openMs, wallMs, cpuMs;
long loadedBytes, allocated;
long start = Stopwatch.GetTimestamp();
using (var model = loader.Load(path))
{
    loadMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    if (model.Descriptor.Profile != profile) throw new InvalidDataException($"Expected {profile}, got {model.Descriptor.Profile}.");
    loadedBytes = loader.Budget.ReservedBytes;
    start = Stopwatch.GetTimestamp();
    var limits = new InferenceRuntimeOptions { WorkerCount = workers, MaxSessions = workers, MaxQueuedTasks = workers, MaxTerminalRecords = 2 };
    if (pages) limits = limits with { MaxWorkspaceBytes = OxrRuntime.WorkspaceBytes(), MaxOperationStateBytes = OxrRuntime.OperationStateBytes() };
    await using var runtime = new InferenceRuntime(loader.Budget, limits);
    var sessions = Enumerable.Range(0, workers).Select(_ => Recognition.Open(family, model, runtime)).ToArray();
    openMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    async Task<Sample> Measure(int lane, Picture picture)
    {
        long t = Stopwatch.GetTimestamp();
        var prediction = await sessions[lane](picture);
        return new(picture.Key, lane, Stopwatch.GetElapsedTime(t).TotalMilliseconds, prediction);
    }
    if (!pages)
    {
        startup[0] = await Measure(0, pictures[0]);
        for (int lane = 0; lane < workers; lane++) startup[lane + 1] = await Measure(lane, pictures[1]);
    }
    async Task RunLane(int lane)
    {
        for (int i = lane; i < samples.Length; i += workers)
            samples[i] = await Measure(lane, pictures[i % pictures.Length]);
    }
    var cpuStart = process.TotalProcessorTime;
    long before = GC.GetTotalAllocatedBytes(true);
    start = Stopwatch.GetTimestamp();
    await Task.WhenAll(Enumerable.Range(0, workers).Select(RunLane));
    wallMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    allocated = GC.GetTotalAllocatedBytes(true) - before;
    cpuMs = (process.TotalProcessorTime - cpuStart).TotalMilliseconds;
}
if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || scheduler.ActiveCompute != 0)
    throw new InvalidOperationException("Model, session or CPU reservation leaked.");
process.Refresh();
long peak = process.PeakWorkingSet64;
using var file = File.OpenRead(path);
var report = new Run(started, RuntimeInformation.OSDescription, RuntimeInformation.FrameworkDescription,
    RuntimeInformation.ProcessArchitecture.ToString(), CpuName(), Environment.ProcessorCount,
    family, profile, Convert.ToHexString(SHA256.HashData(file)).ToLowerInvariant(), file.Length, args[3], loader.Kernels.Mode.ToString(),
    workers, rounds, loadMs, openMs, wallMs, cpuMs, loadedBytes, loader.Budget.HighWaterBytes, peak, allocated,
    loader.Budget.ReservedBytes, loader.Budget.ActiveSessions, scheduler.ActiveCompute, scheduler.MaxConcurrency, scheduler.HighWaterCompute,
    pictures.Select(p => new Input(p.Key, p.Truth, p.Sha256, p.Width, p.Height)).ToArray(), startup, samples);
Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(args[6]))!);
File.WriteAllText(args[6], JsonSerializer.Serialize(report, DemoJson.Default.Run));
foreach (var sample in samples.Take(pictures.Length)) Console.WriteLine($"{sample.Key} {sample.Ms:F1} ms [{sample.Output.Text}]");
Console.WriteLine($"PASS {family} {args[3]}/{workers} {samples.Length} images in {wallMs:F1} ms");
return 0;

static string CpuName()
{
    if (!X86Base.IsSupported || (uint)X86Base.CpuId(unchecked((int)0x80000000), 0).Eax < 0x80000004) return RuntimeInformation.ProcessArchitecture.ToString();
    Span<int> words = stackalloc int[12];
    for (int i = 0; i < 3; i++)
        (words[4*i], words[4*i+1], words[4*i+2], words[4*i+3]) = X86Base.CpuId(unchecked((int)0x80000002) + i, 0);
    return Encoding.ASCII.GetString(MemoryMarshal.AsBytes(words)).Trim('\0', ' ');
}

internal record Input(string Key, string Truth, string Sha256, int Width, int Height);
internal record Sample(string Key, int Lane, double Ms, Prediction Output);
internal record Run(DateTimeOffset Started, string OS, string Framework, string Arch, string Cpu, int LogicalProcessors,
    string Family, string Profile, string ModelSha256, long ModelBytes, string Mode, string Dispatch, int Workers,
    int Rounds, double LoadMs, double OpenMs, double WallMs, double CpuMs, long LoadedBytes, long BudgetPeakBytes,
    long PeakWorkingSetBytes, long AllocatedBytes, long FinalBytes, int FinalSessions, int FinalCompute,
    int CpuPermits, int PeakCompute, Input[] Inputs, Sample[] Startup, Sample[] Samples);
[JsonSerializable(typeof(Run))]
internal partial class DemoJson : JsonSerializerContext;
