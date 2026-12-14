using Maomi.LLM.Runtime.Models.Embedding.MultilingualMiniLM;
using Maomi.LLM.Runtime.Models.Embedding.MpNet;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualE5;
using Maomi.LLM.Runtime.Models.Embedding.Nomic;
using Maomi.LLM.Runtime.Models.Embedding.Granite;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;




namespace Maomi.LLM.Embedding.Community.Benchmarks;

internal static class Program
{
    private static async Task<int> Main(string[] args)
    {
        try
        {
            if (args.Length % 2 != 0) throw new ArgumentException("Expected flag/value pairs.");
            Dictionary<string, string> flags = new(StringComparer.Ordinal);
            for (int i = 0; i < args.Length; i += 2)
                if (args[i] is not ("--root" or "--json" or "--sessions" or "--threads" or "--iterations" or "--warmup") || !flags.TryAdd(args[i], args[i + 1]))
                    throw new ArgumentException("Unknown or duplicate flag.");
            string root = Path.GetFullPath(flags["--root"]), output = Path.GetFullPath(flags["--json"]);
            if (output.StartsWith(Path.TrimEndingDirectorySeparator(root) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase))
                throw new ArgumentException("Write reports outside the model root.");
            int sessions = Number(flags, "--sessions", 1, 1, 4), threads = Number(flags, "--threads", 1, 1, 4),
                iterations = Number(flags, "--iterations", 4, 1, 1000), warmup = Number(flags, "--warmup", 1, 1, 20);
            List<ModelReport> reports = [];
            foreach (var definition in new EncoderDefinition[] { MultilingualMiniLMEmbeddingRuntime.Definition,MpNetEmbeddingRuntime.Definition,MultilingualE5EmbeddingRuntime.Definition,NomicEmbeddingRuntime.Definition,GraniteEmbeddingRuntime.Definition })
                reports.Add(await Measure(root, definition, sessions, threads, iterations, warmup));
            var report = new RunReport(DateTimeOffset.UtcNow, RuntimeInformation.FrameworkDescription, RuntimeInformation.OSDescription,
                Environment.ProcessorCount, System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported,
                "Public Core Submit/Completion including input processing and owned results; native source F32/BF16 accumulated F32. SHA verification warms file cache. Process-order load/first, not disk-cold. Auto kernels/FMA disabled. Whole-process GC deltas include Core workers and bounded harness overhead. Percentiles are nearest-rank raw wall samples under current host load; no capacity or isolated-latency guarantee.", reports.ToArray());
            Directory.CreateDirectory(Path.GetDirectoryName(output)!); File.WriteAllText(output, JsonSerializer.Serialize(report, ReportJson.Default.RunReport));
            return 0;
        }
        catch (Exception error) { Console.Error.WriteLine("FAIL " + error); return 1; }
    }
    private static int Number(Dictionary<string, string> flags, string key, int fallback, int min, int max)
    {
        int value = flags.TryGetValue(key, out var text) ? int.Parse(text, System.Globalization.CultureInfo.InvariantCulture) : fallback;
        if (value < min || value > max) throw new ArgumentOutOfRangeException(key); return value;
    }
    private static async Task<ModelReport> Measure(string root, EncoderDefinition definition, int sessions, int threads, int iterations, int warmup)
    {
        var adapter = definition.Family switch { "multilingualminilm" => MultilingualMiniLMEmbeddingRuntime.Adapter, "mpnet" => MpNetEmbeddingRuntime.Adapter, "multilinguale5" => MultilingualE5EmbeddingRuntime.Adapter, "nomic" => NomicEmbeddingRuntime.Adapter, "granite" => GraniteEmbeddingRuntime.Adapter, _ => throw new ArgumentException("Family") };
        var loader = new ModelLoader(new()
        {
            MaxControlledBytes = 3L * 1024 * 1024 * 1024, MaxSessions = 8, MaxCpuConcurrency = threads,
            CpuKernels = new() { Fma = Maomi.LLM.Runtime.Execution.FmaMode.Disabled }
        }, adapters: new(adapter));
        string path = Path.Combine(root, definition.Id, "model.safetensors");
        using (var stream = File.OpenRead(path)) Require(Convert.ToHexStringLower(SHA256.HashData(stream)) == definition.SourceWeightSha256, "Source SHA256.");
        long allocated = GC.GetTotalAllocatedBytes(true), tick = Stopwatch.GetTimestamp();
        using var model = loader.Load(path);
        double loadMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds; long loadBytes = GC.GetTotalAllocatedBytes(true) - allocated;
        var runtime = model.CreateInferenceRuntime(new() { WorkerCount = threads, MaxSessions = sessions, MaxQueuedTasks = sessions, MaxTerminalRecords = 0 });
        List<InferenceSession<string, EmbeddingResult>> workers = [];
        List<WorkloadReport> workloads = [];
        double firstMs; long firstBytes; long idleBytes; int firstTokens;
        try
        {
            for (int i = 0; i < sessions; i++) workers.Add(definition.Family switch
            { "multilingualminilm" => runtime.CreateMultilingualMiniLMEmbeddingSession(model), "mpnet" => runtime.CreateMpNetEmbeddingSession(model), "multilinguale5" => runtime.CreateMultilingualE5EmbeddingSession(model), "nomic" => runtime.CreateNomicEmbeddingSession(model), "granite" => runtime.CreateGraniteEmbeddingSession(model), _ => throw new ArgumentException("Family") });
            idleBytes = loader.Budget.ReservedBytes - model.ControlledBytes;
            allocated = GC.GetTotalAllocatedBytes(true); tick = Stopwatch.GetTimestamp();
            var first = await workers[0].Submit("hello world").Completion;
            firstMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds; firstBytes = GC.GetTotalAllocatedBytes(true) - allocated;
            Check(first, definition.HiddenSize); firstTokens = first.Output!.TokenCount;
            // "a" is exactly one content token in all five frozen tokenizers.
            // "hello" splits into two Unigram pieces and would silently truncate a
            // nominal 64-word workload at MiniLM's 128-token bound.
            string word = "a";
            foreach (var workload in new[] { ("short", "hello world"), ("medium64", string.Join(' ', Enumerable.Repeat(word, 64))), ("max-bound", string.Join(' ', Enumerable.Repeat(word, definition.MaxTokens-2))) })
            {
                await Task.WhenAll(workers.Select(async session => { for (int i = 0; i < warmup; i++) Check(await session.Submit(workload.Item2).Completion, definition.HiddenSize); }));
                allocated = GC.GetTotalAllocatedBytes(true);
                using var process = Process.GetCurrentProcess(); var cpu = process.TotalProcessorTime; tick = Stopwatch.GetTimestamp();
                var batches = await Task.WhenAll(workers.Select(async session =>
                {
                    TimingSample[] samples = new TimingSample[iterations];
                    for (int i = 0; i < samples.Length; i++)
                    {
                        long start = Stopwatch.GetTimestamp(); var result = await session.Submit(workload.Item2).Completion;
                        double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds; Check(result, definition.HiddenSize);
                        samples[i] = new(elapsed, result.Output!.TokenCount);
                    }
                    return samples;
                }));
                double seconds = Stopwatch.GetElapsedTime(tick).TotalSeconds;
                long bytes = GC.GetTotalAllocatedBytes(true) - allocated; process.Refresh();
                double cpuSeconds = (process.TotalProcessorTime - cpu).TotalSeconds;
                var samples = batches.SelectMany(x => x).ToArray(); var times = samples.Select(x => x.Milliseconds).Order().ToArray();
                double Q(double p) => times[(int)Math.Ceiling(times.Length * p) - 1];
                workloads.Add(new(workload.Item1, samples[0].Tokens, sessions, threads, iterations, warmup, Q(.5), Q(.95), Q(.99),
                    samples.Length / seconds, samples.Sum(x => x.Tokens) / seconds, (double)bytes / samples.Length, cpuSeconds,
                    loader.Budget.ReservedBytes, process.WorkingSet64, loader.CpuScheduler.HighWaterCompute, samples));
            }
        }
        finally { await runtime.DisposeAsync(); model.Dispose(); }
        Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0, "Final controlled resources.");
        loader.CpuScheduler.Dispose();
        var report = new ModelReport(definition.Id, definition.SourceWeightSha256, (definition.Family=="granite"?"BF16":"F32"), definition.HiddenSize, definition.Layers,
            loader.Kernels.Mode.ToString(), loader.Kernels.UsesFma, loadMs, loadBytes, firstMs, firstBytes, firstTokens, model.ControlledBytes,
            idleBytes, loader.Budget.HighWaterBytes, 0, 0, workloads.ToArray());
        Console.WriteLine($"PASS {definition.Id} dim={definition.HiddenSize} layers={definition.Layers} source={(definition.Family=="granite"?"BF16":"F32")} actual={loader.Kernels.Mode} load={loadMs:F2}ms first={firstMs:F2}ms resources=0");
        foreach (var workload in workloads) Console.WriteLine($"  {workload.Name} tokens={workload.Tokens} p50/p95={workload.P50Ms:F3}/{workload.P95Ms:F3}ms allocated={workload.ManagedBytesPerRun:F0}B/run CPU-high-water={workload.CpuHighWater}");
        return report;
    }
    private static void Check(InferenceResult<EmbeddingResult> result, int width)
    { Require(result.Status == InferenceTaskStatus.Completed && result.Output?.Vector.Count == width && !result.Output.Truncated && result.Output.Vector.All(float.IsFinite) && Math.Abs(result.Output.Vector.Sum(x => (double)x * x) - 1) <= 1e-5, "Invalid or truncated benchmark output: " + result.Error); }
    private static void Require(bool value, string message) { if (!value) throw new InvalidDataException(message); }
}

internal sealed record TimingSample(double Milliseconds, int Tokens);
internal sealed record WorkloadReport(string Name, int Tokens, int Sessions, int CpuPermits, int IterationsPerSession, int WarmupPerSession,
    double P50Ms, double P95Ms, double P99Ms, double RequestsPerSecond, double TokensPerSecond, double ManagedBytesPerRun,
    double ProcessCpuSeconds, long ControlledWithSessionsBytes, long WorkingSetBytes, int CpuHighWater, TimingSample[] Samples);
internal sealed record ModelReport(string Id, string SourceSha256, string SourceDtype, int Dimensions, int Layers, string ActualMode, bool Fma,
    double LoadMs, long LoadManagedBytes, double FirstMs, long FirstManagedBytes, int FirstTokens, long ModelControlledBytes,
    long IdleSessionBytes, long ControlledHighWaterBytes, long FinalReservedBytes, int FinalSessions, WorkloadReport[] Workloads);
internal sealed record RunReport(DateTimeOffset Timestamp, string Framework, string Os, int LogicalProcessors, bool DynamicCode,
    string Scope, ModelReport[] Models);
[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase, WriteIndented = true)]
[JsonSerializable(typeof(RunReport))]
internal partial class ReportJson : JsonSerializerContext;
