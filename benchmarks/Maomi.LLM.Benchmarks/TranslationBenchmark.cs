using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Marian;

namespace Maomi.LLM.Benchmarks;

internal static class TranslationBenchmark
{
    internal static int Run(string[] args)
    {
        Dictionary<string, string> o = new(StringComparer.Ordinal);
        if (args.Length % 2 != 0) throw new ArgumentException("Each translation option needs one value.");
        for (int i = 0; i < args.Length; i += 2)
            if (args[i] is not ("--translation" or "--json" or "--text" or "--corpus" or "--iterations" or "--warmup" or "--threads" or "--sessions" or "--mode" or "--max-new-tokens" or "--timeout-seconds" or "--compatibility-probe" or "--execution") || !o.TryAdd(args[i], args[i + 1]))
                throw new ArgumentException("Unknown or duplicate translation option.");
        int Number(string key, int fallback, int min, int max) => !o.TryGetValue(key, out string? value) ? fallback : int.TryParse(value, out int n) && n >= min && n <= max ? n : throw new ArgumentException($"Invalid {key}; expected {min}..{max}.");
        string path = Path.GetFullPath(o["--translation"]), output = Path.GetFullPath(o.GetValueOrDefault("--json") ?? throw new ArgumentException("--json is required."));
        int iterations = Number("--iterations", 5, 1, 1000), warmup = Number("--warmup", 1, 0, 100), threads = Number("--threads", 1, 1, 64), workers = Number("--sessions", 1, 1, 16), maxTokens = Number("--max-new-tokens", 160, 1, 160);
        CpuKernelMode mode = o.GetValueOrDefault("--mode", "auto") switch { "auto" => CpuKernelMode.Auto, "scalar" => CpuKernelMode.Scalar, "avx2" => CpuKernelMode.Avx2, _ => throw new ArgumentException("Invalid --mode.") };
        string text = o.GetValueOrDefault("--text", "Hello, world!");
        using CancellationTokenSource timeout = new(TimeSpan.FromSeconds(Number("--timeout-seconds", 600, 1, 86400)));
        using FileStream file = File.OpenRead(path); string sha = Convert.ToHexStringLower(SHA256.HashData(file));
        if (o.TryGetValue("--compatibility-probe", out string? probe))
        {
            if (!bool.TryParse(probe, out bool enabled)) throw new ArgumentException("--compatibility-probe must be true or false.");
            if (enabled) return Probe(path, output, sha);
        }
        ModelLoader loader = ModuleComposition.CreateLoader(new() { MaxControlledBytes = 1024L * 1024 * 1024, MaxCpuConcurrency = threads, CpuKernels = new() { Mode = mode, Fma = FmaMode.Disabled } });
        string execution = o.GetValueOrDefault("--execution", "inference");
        if (execution is not ("inference" or "sync")) throw new ArgumentException("--execution must be inference or sync.");
        MarianTranslationSession[] sessions = []; MarianTranslationInferenceSession[] taskSessions = [];
        InferenceRuntime? runtime = null; LoadedModel? model = null;
        long idleControlled = 0; int finalTasks = 0, finalSessions = 0;
        TranslationSample[] first = [], samples = []; List<TranslationSample> corpus = [];
        double loadMs = 0, sessionMs = 0, seconds = 0, cpuSeconds = 0; long allocated = 0, rss = 0, peak = 0, privateBytes = 0, resident = 0;
        string actualMode = ""; bool fma = false;
        try
        {
            long tick = Stopwatch.GetTimestamp(); model = loader.Load(path, timeout.Token); loadMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            actualMode = model.Kernels.Mode.ToString(); fma = model.Kernels.UsesFma; resident = model.ControlledBytes;
            tick = Stopwatch.GetTimestamp();
            if (execution == "inference")
            {
                runtime = model.CreateInferenceRuntime(new() { WorkerCount = threads, MaxSessions = workers, MaxQueuedTasks = workers, MaxTerminalRecords = workers });
                List<MarianTranslationInferenceSession> created = [];
                try { for (int i = 0; i < workers; i++) created.Add(runtime.CreateMarianTranslationSession(model, new() { MaxNewTokens = maxTokens })); }
                finally { taskSessions = created.ToArray(); }
            }
            else
            {
                List<MarianTranslationSession> created = [];
                try { for (int i = 0; i < workers; i++) created.Add(model.CreateMarianTranslationSession(new() { MaxNewTokens = maxTokens })); }
                finally { sessions = created.ToArray(); }
            }
            idleControlled = loader.Budget.ReservedBytes;
            MarianTranslationResult RunOne(int worker, string input)
            {
                if (execution == "sync") return sessions[worker].Run(input, timeout.Token);
                var result = taskSessions[worker].Submit(input, cancellationToken: timeout.Token).Completion.GetAwaiter().GetResult();
                if (result.Status != InferenceTaskStatus.Completed) throw new InvalidOperationException(result.Error?.Message ?? result.Status.ToString());
                return result.Output!;
            }
            sessionMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            TranslationSample Measure(int worker, int iteration, string input, string id)
            {
                long allocation = GC.GetTotalAllocatedBytes(false), start = Stopwatch.GetTimestamp();
                var result = RunOne(worker, input); double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                long bytes = GC.GetTotalAllocatedBytes(false) - allocation;
                return new(worker, iteration, id, Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(input))), input, ms, bytes,
                    result.Text, result.TokenIds.ToArray(), result.SourceTokenCount, result.GeneratedTokenCount, result.ReachedTokenLimit);
            }
            first = Enumerable.Range(0, workers).Select(i => Measure(i, -1, text, "first")).ToArray();
            for (int worker = 0; worker < workers; worker++) for (int i = 0; i < warmup; i++) RunOne(worker, text);
            using Process process = Process.GetCurrentProcess(); process.Refresh(); TimeSpan cpuStart = process.TotalProcessorTime;
            long allocationStart = GC.GetTotalAllocatedBytes(true), started = Stopwatch.GetTimestamp();
            Task<TranslationSample[]>[] tasks = Enumerable.Range(0, workers).Select(worker => Task.Run(() =>
            {
                TranslationSample[] measured = new TranslationSample[iterations];
                for (int i = 0; i < iterations; i++) measured[i] = Measure(worker, i, text, "hot");
                return measured;
            })).ToArray();
            Task.WhenAll(tasks).GetAwaiter().GetResult();
            seconds = Stopwatch.GetElapsedTime(started).TotalSeconds; allocated = GC.GetTotalAllocatedBytes(true) - allocationStart;
            process.Refresh(); cpuSeconds = (process.TotalProcessorTime - cpuStart).TotalSeconds; samples = tasks.SelectMany(t => t.Result).ToArray();
            if (o.TryGetValue("--corpus", out string? corpusPath))
            {
                int index = 0;
                foreach (string line in File.ReadLines(corpusPath))
                {
                    if (string.IsNullOrWhiteSpace(line)) continue;
                    if (++index > 1024) throw new ArgumentException("Corpus exceeds 1024 rows.");
                    using JsonDocument row = JsonDocument.Parse(line);
                    var prediction = Measure(0, index - 1, row.RootElement.GetProperty("source").GetString()!, row.RootElement.GetProperty("id").GetString()!); corpus.Add(prediction);
                    Console.WriteLine($"corpus {index} {prediction.Id}: {prediction.Milliseconds:F1} ms; {prediction.Text}");
                }
            }
            process.Refresh(); rss = process.WorkingSet64; peak = process.PeakWorkingSet64; privateBytes = process.PrivateMemorySize64;
        }
        finally
        {
            foreach (var s in sessions) s.Dispose();
            if (runtime is not null) { runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); finalTasks = runtime.ActiveTaskCount; finalSessions = runtime.SessionCount; }
            model?.Dispose(); loader.CpuScheduler.Dispose();
        }
        double[] times = samples.Select(s => s.Milliseconds).Order().ToArray();
        double Quantile(double p) => times[(int)Math.Ceiling(times.Length * p) - 1];
        string? corpusSha = null;
        if (o.TryGetValue("--corpus", out string? sourcePath)) { using var source = File.OpenRead(sourcePath); corpusSha = Convert.ToHexStringLower(SHA256.HashData(source)); }
        TranslationReport report = new(DateTime.UtcNow.ToString("O"), path, sha, file.Length, RuntimeInformation.FrameworkDescription, RuntimeInformation.OSDescription,
            CpuName(), Environment.ProcessorCount, mode.ToString(), actualMode, fma,
            threads, workers, iterations, warmup, maxTokens, loadMs, sessionMs, Quantile(.5), Quantile(.95), Quantile(.99), seconds,
            samples.Length / seconds, samples.Sum(s => s.GeneratedTokens) / seconds, allocated, cpuSeconds, resident, loader.Budget.HighWaterBytes, loader.Budget.ReservedBytes,
            rss, peak, privateBytes, corpusSha,
            "CPU public translation task/sync facade; shared host CPU load; greedy, F32 activations, packed weights, forced final EOS, FMA disabled. Hash precedes load and warms OS cache. First is per-session/process cold, not cache eviction. Hot timings include scheduler admission/queues; threads are shared request permits, not intra-op GEMM threads. Quantiles are nearest-rank over the stated small sample count, not SLOs. Per-sample allocation is process-wide and may overlap concurrent sessions; hot total includes worker allocations and sample instrumentation; process memory includes optional corpus. Controlled bytes are policy reservations, not RSS. Generated tokens include EOS and exclude start. ReachedTokenLimit records forced stopping.", first, samples, corpus.ToArray(), execution, idleControlled, loader.Budget.ActiveSessions, finalTasks, finalSessions);
        Directory.CreateDirectory(Path.GetDirectoryName(output)!); File.WriteAllText(output, JsonSerializer.Serialize(report, TranslationJsonContext.Default.TranslationReport));
        Console.WriteLine($"translation {actualMode} sessions={workers} permits={threads}: load={loadMs:F1} ms; p50/p95={report.P50Ms:F1}/{report.P95Ms:F1} ms; {report.GeneratedTokensPerSecond:F1} tokens/s; after-unload={report.ControlledAfterUnloadBytes}");
        return report.ControlledAfterUnloadBytes == 0 && report.ActiveSessionsAfterUnload == 0 && report.ActiveTasksAfterUnload == 0 && report.RuntimeSessionsAfterUnload == 0 ? 0 : 1;
    }
    private static int Probe(string path, string output, string sha)
    {
        var loader = ModuleComposition.CreateLoader(new() { MaxControlledBytes = 1024L * 1024 * 1024 });
        ModelDescriptor descriptor;
        bool supported = false; string? error = null;
        try
        {
            descriptor = loader.Inspect(path);
            try { using var model = loader.Load(path); supported = true; }
            catch (EngineException failure) { error = failure.Code.ToString(); }
        }
        finally { loader.CpuScheduler.Dispose(); }
        var report = new TranslationProbeReport(path, sha, descriptor.FileFormat?.ToString(), descriptor.Capability.Format.ToString(), descriptor.Architecture,
            descriptor.Capability.Compute.ToString(), true, supported, error, loader.Budget.ReservedBytes, null,
            descriptor.Capability.Issues.Select(i => new TranslationProbeIssue(i.Code.ToString(), i.ObjectName, i.Message)).ToArray());
        Directory.CreateDirectory(Path.GetDirectoryName(output)!);
        File.WriteAllText(output, JsonSerializer.Serialize(report, TranslationJsonContext.Default.TranslationProbeReport));
        Console.WriteLine($"translation probe: format={report.ContainerStatus}; architecture={report.Architecture}; load={report.LoadSupported}; error={report.LoadError}");
        return report.ControlledAfterUnloadBytes == 0 ? 0 : 1;
    }
    private static string CpuName()
    {
        if (System.Runtime.Intrinsics.X86.X86Base.IsSupported)
        {
            uint maximum = unchecked((uint)System.Runtime.Intrinsics.X86.X86Base.CpuId(unchecked((int)0x80000000), 0).Eax);
            if (maximum >= 0x80000004)
            {
                Span<byte> brand = stackalloc byte[48];
                for (int i = 0; i < 3; i++)
                {
                    var part = System.Runtime.Intrinsics.X86.X86Base.CpuId(unchecked((int)(0x80000002U + i)), 0);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(brand[(i * 16)..], part.Eax);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(brand[(i * 16 + 4)..], part.Ebx);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(brand[(i * 16 + 8)..], part.Ecx);
                    System.Buffers.Binary.BinaryPrimitives.WriteInt32LittleEndian(brand[(i * 16 + 12)..], part.Edx);
                }
                return Encoding.ASCII.GetString(brand).Trim('\0', ' ');
            }
        }
        return Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER") ?? "unknown";
    }
}

internal sealed record TranslationSample(int Worker, int Iteration, string Id, string InputSha256, string Input, double Milliseconds, long ManagedAllocatedBytes,
    string Text, int[] TokenIds, int SourceTokens, int GeneratedTokens, bool ReachedTokenLimit);
internal sealed record TranslationReport(string TimestampUtc, string Model, string ModelSha256, long ModelFileBytes, string Runtime, string Os, string Cpu, int LogicalProcessors,
    string RequestedMode, string ActualMode, bool Fma, int CpuPermits, int Sessions, int IterationsPerSession, int WarmupPerSession, int MaxNewTokens,
    double LoadMs, double SessionConstructionMs, double P50Ms, double P95Ms, double P99Ms, double MeasuredSeconds, double RequestsPerSecond, double GeneratedTokensPerSecond,
    long MeasuredManagedAllocatedBytes, double HotCpuSeconds, long ModelControlledBytes, long ControlledHighWaterBytes, long ControlledAfterUnloadBytes,
    long WorkingSetBytes, long PeakWorkingSetBytes, long PrivateBytes, string? CorpusSha256, string MeasurementScope, TranslationSample[] First, TranslationSample[] Samples, TranslationSample[] Corpus, string Execution, long ControlledAfterSessionCreationBytes, int ActiveSessionsAfterUnload, int ActiveTasksAfterUnload, int RuntimeSessionsAfterUnload);
internal sealed record TranslationProbeIssue(string Code, string Object, string Message);
internal sealed record TranslationProbeReport(string Model, string ModelSha256, string? FileFormat, string ContainerStatus, string? Architecture, string Compute,
    bool LoadAttempted, bool LoadSupported, string? LoadError, long ControlledAfterUnloadBytes, double? InferenceMs, TranslationProbeIssue[] Issues);
[JsonSerializable(typeof(TranslationReport))]
[JsonSerializable(typeof(TranslationProbeReport))]
[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
internal partial class TranslationJsonContext : JsonSerializerContext;
