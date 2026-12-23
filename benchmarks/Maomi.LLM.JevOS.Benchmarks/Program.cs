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
using Q4 = Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;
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
        string sha = Hash(modelPath)!; long disk = new FileInfo(modelPath).Length;
        bool q4 = sha switch
        {
            Q4.JevOsRuntime.ModelSha256 => true,
            JevOsRuntime.ModelSha256 => false,
            _ => IsMixedQuantization(modelPath)
        };
        string prompt = q4 ? Q4.JevOsSession.BuildPrompt(evidence, question) : JevOsSession.BuildPrompt(evidence, question);
        var defaults = q4 ? Q4.JevOsRuntime.CreateEngineOptions() : JevOsRuntime.CreateEngineOptions();
        var engine = defaults with { MaxCpuConcurrency = threads, MaxSessions = sessions, CpuKernels = new() { Mode = requested } };
        var adapter = q4 ? Q4.JevOsRuntime.Adapter : JevOsRuntime.Adapter;
        var loader = new ModelLoader(engine, adapters: new ModelAdapterRegistry(adapter));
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
                    async Task<JevOsResult> QueryQ8(JevOsSession session)
                    {
                        if (api == "sync") return session.RunPrompt(prompt);
                        var result = await session.Submit(JevOsRequest.RunPrompt(prompt)).Completion.ConfigureAwait(false);
                        return Completed(result).Binary!;
                    }
                    async Task<Q4.JevOsResult> QueryQ4(Q4.JevOsSession session)
                    {
                        if (api == "sync") return session.RunPrompt(prompt);
                        var result = await session.Submit(Q4.JevOsRequest.RunPrompt(prompt)).Completion.ConfigureAwait(false);
                        return Completed(result).Binary!;
                    }
                    try
                    {
                        if (q4)
                            Measure<Q4.JevOsSession, Q4.JevOsResult>(() => Q4.JevOsRuntime.CreateJevOsSession(model, runtime), s => s.TokenizePrompt(prompt).Length,
                                QueryQ4, r => new(r.NoLogit, r.YesLogit, r.YesProbability));
                        else
                            Measure<JevOsSession, JevOsResult>(() => model.CreateJevOsSession(runtime), s => s.TokenizePrompt(prompt).Length,
                                QueryQ8, r => new(r.NoLogit, r.YesLogit, r.YesProbability));
                    }
                    finally { runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
                }
            }
            catch (EngineException error) { failure = error.Code + ": " + error.Message; }
        }
        void Measure<TSession, TResult>(Func<TSession> create, Func<TSession, int> countTokens,
            Func<TSession, Task<TResult>> query, Func<TResult, Answer> snapshot) where TSession : class, IDisposable
        {
            var active = new TSession[sessions];
            try
            {
                for (int i = 0; i < sessions; i++) active[i] = create();
                sessionBytes = loader.Budget.ReservedBytes - modelBytes;
                tokens = countTokens(active[0]);
                started = Stopwatch.GetTimestamp(); var first = query(active[0]).GetAwaiter().GetResult(); firstMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
                answers.Add(snapshot(first));
                for (int worker = 0; worker < sessions; worker++) for (int i = 0; i < warmup; i++) _ = query(active[worker]).GetAwaiter().GetResult();
                double[][] measured = Enumerable.Range(0, sessions).Select(_ => new double[iterations]).ToArray();
                Answer[][] values = Enumerable.Range(0, sessions).Select(_ => new Answer[iterations]).ToArray();
                long before = GC.GetTotalAllocatedBytes(true); started = Stopwatch.GetTimestamp();
                Task[] jobs = Enumerable.Range(0, sessions).Select(worker => Task.Run(async () =>
                {
                    for (int i = 0; i < iterations; i++)
                    {
                        long tick = Stopwatch.GetTimestamp(); var result = await query(active[worker]).ConfigureAwait(false);
                        measured[worker][i] = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                        values[worker][i] = snapshot(result);
                    }
                })).ToArray();
                Task.WhenAll(jobs).GetAwaiter().GetResult();
                elapsed = Stopwatch.GetElapsedTime(started).TotalSeconds; allocated = GC.GetTotalAllocatedBytes(true) - before;
                latencies.AddRange(measured.SelectMany(a => a)); answers.AddRange(values.SelectMany(a => a));
                throughput = latencies.Count / elapsed; executed = true;
            }
            finally { foreach (var session in active) session?.Dispose(); }
        }
        process.Refresh();
        double? Quantile(double q) => latencies.Count == 0 ? null : latencies.Order().ElementAt((int)Math.Ceiling(latencies.Count * q) - 1);
        var report = new BenchReport(DateTime.UtcNow.ToString("O"), RuntimeInformation.FrameworkDescription, RuntimeInformation.OSDescription,
            Environment.ProcessorCount, modelPath, sha, disk, Hash(Path.Combine(AppContext.BaseDirectory, "Maomi.LLM.Runtime.dll")),
            Hash(Path.Combine(AppContext.BaseDirectory, q4 ? "Maomi.LLM.Runtime.Jev.JevOS.Q4.dll" : "Maomi.LLM.Runtime.Jev.JevOS.dll")),
            requested.ToString(), loader.Kernels.Mode.ToString(), loader.Kernels.UsesFma,
            q4 ? "JevOS v4 Q4_K_M, CPU" : "JevOS v4 Q8_0, CPU",
            threads, sessions, iterations, warmup, Environment.GetEnvironmentVariable("DOTNET_TieredCompilation") ?? "default", evidence, question, tokens,
            descriptor.Capability.Format.ToString(), descriptor.Architecture, descriptor.Capability.Compute.ToString(),
            descriptor.Capability.Issues.Select(i => i.Code + "/" + i.ObjectName + ": " + i.Message).ToArray(), executed, failure,
            inspectMs, loadMs, firstMs, elapsed, throughput, Quantile(.5), Quantile(.95), Quantile(.99), latencies.ToArray(), allocated,
            (process.TotalProcessorTime - cpuStarted).TotalSeconds, process.WorkingSet64, process.PeakWorkingSet64, process.PrivateMemorySize64,
            modelBytes, sessionBytes, loader.Budget.HighWaterBytes, loader.Budget.ReservedBytes, loader.Budget.ActiveSessions, scheduler.ActiveCompute, scheduler.QueuedOperations, scheduler.HighWaterCompute,
            answers.ToArray(), "API=" + api + ". Hashing warms OS cache. Load excludes SHA and session creation. First inference includes first-touch/JIT. Timed requests include tokenization, Core task admission and result snapshots. Sessions share compute permits. Core workers own scratch. Unsupported inference metrics are null.");
        File.WriteAllText(json, JsonSerializer.Serialize(report, BenchJsonContext.Default.BenchReport));
        Console.WriteLine($"JevOS executed={executed}; tokens={tokens}; mode={report.SelectedMode}/FMA={report.Fma}; p50={report.P50Ms:F2}ms; reservedAfter={report.ReservedAfterDispose}");
        return executed && report.ReservedAfterDispose == 0 && report.ActiveSessionsAfterDispose == 0 && report.ActiveComputeAfterDispose == 0 && report.QueuedAfterDispose == 0 ? 0 : 3;
    }
    // Repacked weights may have a different hash. ModelLoader.Inspect
    // still validates the selected profile and reports malformed input.
    private static bool IsMixedQuantization(string path)
    {
        try
        {
            using var stream = File.OpenRead(path);
            var gguf = GgufReader.Read(stream, JevOsRuntime.CreateEngineOptions().GgufReadLimits);
            return gguf.Metadata.TryGetValue("general.file_type", out var type) && type.Value is 15u;
        }
        catch (EngineException) { return false; }
    }

    private static T Completed<T>(InferenceResult<T> result) where T : class
    {
        if (result.Status != InferenceTaskStatus.Completed)
            throw new EngineException(result.Error?.Code ?? EngineError.InvalidModelSchema, result.Error?.Message ?? "Task failed.", "inference");
        return result.Output!;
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
