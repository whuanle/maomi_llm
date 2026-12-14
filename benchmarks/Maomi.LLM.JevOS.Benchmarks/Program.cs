using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Models.Jev.JevOS;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.JevOS.Benchmarks;

internal static class Program
{
    public static int Main(string[] args)
    {
        try { return Run(args); }
        catch (Exception e) when (e is ArgumentException or IOException or InvalidDataException or UnauthorizedAccessException or EngineException)
        { Console.Error.WriteLine(e.Message); return 2; }
    }
    private static int Run(string[] args)
    {
        Dictionary<string, string> options = new(StringComparer.Ordinal);
        if (args.Length % 2 != 0) throw new ArgumentException("Every option requires a value.");
        for (int i = 0; i < args.Length; i += 2)
            if (args[i] is not ("--model" or "--json" or "--mode" or "--threads" or "--sessions" or "--iterations" or "--warmup" or "--evidence" or "--question" or "--api") || !options.TryAdd(args[i], args[i + 1])) throw new ArgumentException("Unknown or duplicate option.");
        int Bound(string name, int fallback, int minimum, int maximum) => !options.TryGetValue(name, out var text) ? fallback :
            int.TryParse(text, out int value) && value >= minimum && value <= maximum ? value : throw new ArgumentException(name + " outside supported bounds.");
        int threads = Bound("--threads", 1, 1, 16), sessions = Bound("--sessions", 1, 1, 4), iterations = Bound("--iterations", 3, 1, 100), warmup = Bound("--warmup", 1, 0, 100);
        string mode = options.GetValueOrDefault("--mode", "auto"), modelPath = Path.GetFullPath(options.GetValueOrDefault("--model", "G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf"));
        CpuKernelMode requested = mode switch { "auto" => CpuKernelMode.Auto, "scalar" => CpuKernelMode.Scalar, "avx2" => CpuKernelMode.Avx2, _ => throw new ArgumentException("mode must be auto|scalar|avx2") };
        string json = options.GetValueOrDefault("--json") ?? throw new ArgumentException("--json is required.");
        string evidence = options.GetValueOrDefault("--evidence", "Hello."), question = options.GetValueOrDefault("--question", "Is this a greeting?");
        string api = options.GetValueOrDefault("--api", "sync");
        if (api is not ("sync" or "task")) throw new ArgumentException("api must be sync|task");
        string prompt = JevOsSession.BuildPrompt(evidence, question);
        string sha = Hash(modelPath)!; long disk = new FileInfo(modelPath).Length;
        var engine = JevOsRuntime.CreateEngineOptions() with { MaxCpuConcurrency = threads, MaxSessions = sessions, CpuKernels = new() { Mode = requested } };
        var loader = new ModelLoader(engine, adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
        using var scheduler = loader.CpuScheduler;
        long started = Stopwatch.GetTimestamp(); var descriptor = loader.Inspect(modelPath); double inspectMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        double? loadMs = null, firstMs = null, elapsed = null, throughput = null;
        long? allocated = null; int? tokens = null; var latencies = new List<double>(); var answers = new List<Answer>();
        string? failure = null; bool executed = false; long modelBytes = 0, sessionBytes = 0;
        using Process process = Process.GetCurrentProcess(); TimeSpan cpuStarted = process.TotalProcessorTime;
        if (descriptor.Capability.Compute == SupportStatus.Supported)
        {
            try
            {
                started = Stopwatch.GetTimestamp();
                using (var model = loader.Load(modelPath))
                {
                    loadMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds; modelBytes = model.ControlledBytes;
                    var runtime = model.CreateInferenceRuntime(new() { WorkerCount = Math.Min(threads, sessions), MaxSessions = sessions, MaxQueuedTasks = sessions, MaxTerminalRecords = 0 });
                    JevOsSession[] active = new JevOsSession[sessions];
                    try
                    {
                        for (int i = 0; i < sessions; i++) active[i] = model.CreateJevOsSession(runtime);
                        async Task<JevOsResult> Query(int worker)
                        {
                            if (api == "sync") return active[worker].RunPrompt(prompt);
                            var task = active[worker].Submit(JevOsRequest.RunPrompt(prompt));
                            var result = await task.Completion.ConfigureAwait(false);
                            if (result.Status != InferenceTaskStatus.Completed) throw new EngineException(result.Error?.Code ?? EngineError.InvalidModelSchema, result.Error?.Message ?? "Task failed.", "inference");
                            return result.Output!.Binary!;
                        }
                        sessionBytes = loader.Budget.ReservedBytes - modelBytes;
                        tokens = active[0].TokenizePrompt(prompt).Length;
                        started = Stopwatch.GetTimestamp(); var first = Query(0).GetAwaiter().GetResult(); firstMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
                        answers.Add(new(first.NoLogit, first.YesLogit, first.YesProbability));
                        for (int worker = 0; worker < sessions; worker++) for (int i = 0; i < warmup; i++) _ = Query(worker).GetAwaiter().GetResult();
                        double[][] measured = Enumerable.Range(0, sessions).Select(_ => new double[iterations]).ToArray();
                        Answer[][] values = Enumerable.Range(0, sessions).Select(_ => new Answer[iterations]).ToArray();
                        long before = GC.GetTotalAllocatedBytes(true); started = Stopwatch.GetTimestamp();
                        Task[] jobs = Enumerable.Range(0, sessions).Select(worker => Task.Run(async () =>
                        {
                            for (int i = 0; i < iterations; i++)
                            {
                                long tick = Stopwatch.GetTimestamp(); var result = await Query(worker).ConfigureAwait(false);
                                measured[worker][i] = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                                values[worker][i] = new(result.NoLogit, result.YesLogit, result.YesProbability);
                            }
                        })).ToArray();
                        Task.WhenAll(jobs).GetAwaiter().GetResult();
                        elapsed = Stopwatch.GetElapsedTime(started).TotalSeconds; allocated = GC.GetTotalAllocatedBytes(true) - before;
                        latencies.AddRange(measured.SelectMany(a => a)); answers.AddRange(values.SelectMany(a => a));
                        throughput = latencies.Count / elapsed; executed = true;
                    }
                    finally { try { foreach (var session in active) session?.Dispose(); } finally { runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); } }
                }
            }
            catch (EngineException error) { failure = error.Code + ": " + error.Message; }
        }
        process.Refresh();
        double? Quantile(double q) => latencies.Count == 0 ? null : latencies.Order().ElementAt((int)Math.Ceiling(latencies.Count * q) - 1);
        var report = new BenchReport(DateTime.UtcNow.ToString("O"), RuntimeInformation.FrameworkDescription, RuntimeInformation.OSDescription,
            Environment.ProcessorCount, modelPath, sha, disk, Hash(Path.Combine(AppContext.BaseDirectory, "Maomi.LLM.Runtime.dll")),
            Hash(Path.Combine(AppContext.BaseDirectory, "Maomi.LLM.Runtime.Jev.JevOS.dll")), requested.ToString(), loader.Kernels.Mode.ToString(), loader.Kernels.UsesFma,
            "Mapped Q8_0 weights; <=16x4608 F32 dequant tile; Core F32 SIMD/scalar GEMM; scalar RMS/RoPE/SwiGLU; Core scalar F32 attention with double reductions. No native/Python backend.",
            threads, sessions, iterations, warmup, Environment.GetEnvironmentVariable("DOTNET_TieredCompilation") ?? "default", evidence, question, tokens,
            descriptor.Capability.Format.ToString(), descriptor.Architecture, descriptor.Capability.Compute.ToString(),
            descriptor.Capability.Issues.Select(i => i.Code + "/" + i.ObjectName + ": " + i.Message).ToArray(), executed, failure,
            inspectMs, loadMs, firstMs, elapsed, throughput, Quantile(.5), Quantile(.95), Quantile(.99), latencies.ToArray(), allocated,
            (process.TotalProcessorTime - cpuStarted).TotalSeconds, process.WorkingSet64, process.PeakWorkingSet64, process.PrivateMemorySize64,
            modelBytes, sessionBytes, loader.Budget.HighWaterBytes, loader.Budget.ReservedBytes, loader.Budget.ActiveSessions, scheduler.ActiveCompute, scheduler.QueuedOperations, scheduler.HighWaterCompute,
            answers.ToArray(), "API=" + api + ". Hashing warms OS cache. Load excludes SHA and session creation; first inference includes first-touch/JIT. Timed requests include tokenization, Core task admission and result snapshots. Threads are shared compute permits; no intra-request parallelism. Core workers own scratch, sessions have no persistent KV. Tokenization/forward are separate steps. RSS includes CLR and parser; controlled bytes are accounting, not RSS. Workstation may run other jobs; this is not an isolated capacity promise. Unsupported inference metrics are null.");
        File.WriteAllText(json, JsonSerializer.Serialize(report, BenchJsonContext.Default.BenchReport));
        Console.WriteLine($"JevOS executed={executed}; tokens={tokens}; mode={report.SelectedMode}/FMA={report.Fma}; p50={report.P50Ms:F2}ms; reservedAfter={report.ReservedAfterDispose}");
        return executed && report.ReservedAfterDispose == 0 && report.ActiveSessionsAfterDispose == 0 && report.ActiveComputeAfterDispose == 0 && report.QueuedAfterDispose == 0 ? 0 : 3;
    }
    private static string? Hash(string path) { if (!File.Exists(path)) return null; using var input = File.OpenRead(path); return Convert.ToHexStringLower(SHA256.HashData(input)); }
}
internal sealed record Answer(float NoLogit, float YesLogit, double YesProbability);
internal sealed record BenchReport(string TimestampUtc, string Runtime, string Os, int LogicalProcessors, string ModelPath, string? ModelSha256, long FileBytes,
    string? CoreDllSha256, string? ModuleDllSha256, string RequestedMode, string SelectedMode, bool Fma, string Arithmetic,
    int Threads, int Sessions, int IterationsPerSession, int WarmupPerSession, string TieredCompilation, string Evidence, string Question, int? PromptTokens,
    string Format, string? Architecture, string Compute, string[] Issues, bool Executed, string? Failure,
    double InspectMs, double? LoadMs, double? FirstInferenceMs, double? ElapsedSeconds, double? RequestsPerSecond, double? P50Ms, double? P95Ms, double? P99Ms,
    double[] LatenciesMs, long? ManagedAllocatedBytes, double ProcessCpuSeconds, long WorkingSetBytes, long PeakWorkingSetBytes, long PrivateBytes,
    long ModelControlledBytes, long SessionsControlledBytes, long ControlledHighWaterBytes, long ReservedAfterDispose,
    int ActiveSessionsAfterDispose, int ActiveComputeAfterDispose, int QueuedAfterDispose, int CpuHighWater, Answer[] Answers, string Notes);
[JsonSerializable(typeof(BenchReport))]
[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
internal partial class BenchJsonContext : JsonSerializerContext;
