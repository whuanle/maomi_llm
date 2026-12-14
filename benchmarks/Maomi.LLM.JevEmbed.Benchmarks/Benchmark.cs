using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Benchmarks;

internal static class Benchmark
{
    private static readonly ModelCase[] Cases =
    [
        new("qwen2", "jevembed-kalm-mini/maomi/jevembed-f32.gguf", 1988096256,
            "1b6e35a33b87f39e3748312456bf3674f01b0c19a6afa5221074d985fab729b9", 896, "maomi.jevembed-kalm-mini.f32.v1"),
        new("qwen3", "jevembed-qwen3-0.6b/maomi/jevembed-f32.gguf", 2395601824,
            "1948bb187efb3b4dd0b973966e90ff28220b311b7e9c1e1fcc11c2589f850308", 1024, "maomi.jevembed-qwen3-0.6b.f32.v1")
    ];
    private static readonly (string Name, string Text, int Tokens)[] Workloads =
    [
        ("hello", "hello world", 3),
        ("tokens16", string.Join(' ', Enumerable.Repeat("word", 15)), 16),
        ("tokens64", string.Join(' ', Enumerable.Repeat("word", 63)), 64)
    ];

    internal static int Run(Options options)
    {
        // All output/path admission precedes reporting and any model I/O/compute.
        ValidateOutput(options);
        ModelCase[] selected = Cases.Where(c => options.Profile == "both" || options.Profile == c.Id).ToArray();
        AdmitModelPaths(options.ModelRoot, selected);
        ModelReport[] models = selected.Select(c => new ModelReport { Model = c }).ToArray();
        string[] paths = new string[selected.Length];
        string? failure = null;
        try
        {
            // Reject a missing pinned input before any expensive hashing or model work.
            // The admitted, safe root still receives an honest partial failure report.
            for (int i = 0; i < models.Length; i++)
            {
                try { paths[i] = ResolveModel(options.ModelRoot, selected[i].RelativePath); }
                catch (Exception error) { models[i].Status = "Failed"; models[i].Error = error.ToString(); throw; }
            }
            for (int i = 0; i < models.Length; i++)
            {
                ModelReport report = models[i];
                try { RunModel(options, paths[i], report); }
                catch (Exception error) { report.Status = "Failed"; report.Error = error.ToString(); throw; }
                Console.WriteLine($"PASS {report.Model.Id}: {report.Profile}, actual={report.ActualMode}/FMA={report.FmaActual}, finalLedger={report.ReservedAfterBytes}/{report.ActiveSessionsAfter}");
                foreach (WorkloadReport w in report.Workloads)
                    Console.WriteLine($"  {w.Name}: tokens={w.ActualTokens}, p50/p95/p99={w.P50Ms:F3}/{w.P95Ms:F3}/{w.P99Ms:F3}ms, req/s={w.RequestsPerSecond:F3}");
            }
        }
        catch (Exception error) { failure = error.ToString(); Console.Error.WriteLine($"FAIL {error.Message}"); }
        RunReport result = new(1, failure is null ? "Passed" : "Failed", failure, DateTime.UtcNow.ToString("O"),
            RuntimeInformation.FrameworkDescription, RuntimeInformation.OSDescription, RuntimeInformation.ProcessArchitecture.ToString(),
            Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER") ?? "unknown", Environment.ProcessorCount,
            Setting("DOTNET_TieredCompilation", "COMPlus_TieredCompilation"), Setting("DOTNET_TieredPGO", "COMPlus_TieredPGO"),
            Stopwatch.Frequency, options,
            "Exploratory shared-machine public synchronous Run (tokenizer, compute queue, compute, owned output). FMA disabled. SHA verification warms OS cache; load/firstRun are not evicted-cache cold starts. Cases/workloads run in listed order and share prior JIT/cache context. Dedicated private session per worker; warmups precede common barrier. Raw nearest-rank percentiles include compute queue; per-thread allocation surrounds Run only. Wall throughput includes timed harness/validation. Process CPU/RSS/private/peak are separate from controlled ledger. Background compilation/inference may interfere; no exclusive-machine/tail-SLO/speedup claim. Shape/norm/token gates do not replace frozen independent numeric suite.", models);
        // Never truncate an existing path, even if it appeared during compute.
        ValidateOutput(options);
        Directory.CreateDirectory(Path.GetDirectoryName(options.Json)!);
        using (FileStream output = new(options.Json, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            JsonSerializer.Serialize(output, result, ReportJsonContext.Default.RunReport);
        return failure is null ? 0 : 2;
    }

    private static string Setting(string preferred, string fallback) => Environment.GetEnvironmentVariable(preferred)
        ?? Environment.GetEnvironmentVariable(fallback) ?? "default";

    private static void RunModel(Options options, string path, ModelReport report)
    {
        long tick = Stopwatch.GetTimestamp();
        using (FileStream stream = new(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024, FileOptions.SequentialScan))
        {
            Require(stream.Length == report.Model.Bytes, $"Length mismatch: {path}; expected {report.Model.Bytes}, actual {stream.Length}");
            report.ActualSha256 = Convert.ToHexStringLower(SHA256.HashData(stream));
            Require(report.ActualSha256 == report.Model.Sha256, $"SHA256 mismatch: {path}");
        }
        report.VerificationMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
        ModelLoader loader = new(new EngineOptions
        {
            MaxControlledBytes = 4L * 1024 * 1024 * 1024, MaxSessions = options.Sessions, MaxCpuConcurrency = options.Threads,
            CpuKernels = new() { Mode = options.Mode, Fma = FmaMode.Disabled }
        }, adapters: new ModelAdapterRegistry(JevEmbedRuntime.Qwen2Adapter, JevEmbedRuntime.Qwen3Adapter));
        try
        {
            report.ModeRequested = options.Mode.ToString(); report.ActualMode = loader.Kernels.Mode.ToString(); report.FmaActual = loader.Kernels.UsesFma;
            tick = Stopwatch.GetTimestamp();
            ModelDescriptor descriptor = loader.Inspect(path);
            report.InspectMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            report.Format = descriptor.Capability.Format.ToString(); report.Architecture = descriptor.Architecture; report.Profile = descriptor.Profile;
            report.Diagnostics = descriptor.Capability.Issues.Select(i => $"{i.Code}: {i.ObjectName}: {i.Message}").ToArray();
            Require(loader.Budget.ReservedBytes == 0, "Inspect ledger leak");
            Require(descriptor.Capability.Format == FormatStatus.Valid && descriptor.Capability.Architecture == SupportStatus.Supported
                && descriptor.Capability.Compute == SupportStatus.Supported && descriptor.Profile == report.Model.ExpectedProfile,
                $"Unsupported or mismatched profile at {path}: {string.Join("; ", report.Diagnostics)}");
            tick = Stopwatch.GetTimestamp();
            using (LoadedModel model = loader.Load(path))
            {
                report.LoadMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                report.ModelControlledBytes = model.ControlledBytes; report.ModelMappedBytes = model.MappedFileBytes;
                tick = Stopwatch.GetTimestamp();
                using (JevEmbedSession session = model.CreateJevEmbedSession())
                {
                    report.SessionCreationMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                    tick = Stopwatch.GetTimestamp(); EmbeddingResult first = session.Run(Workloads[0].Text);
                    report.FirstRunMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                    Check(first, report.Model.Dimensions, 3);
                    float[] snapshot = first.Vector.ToArray();
                    foreach (var workload in Workloads)
                    {
                        EmbeddingResult validated = session.Run(workload.Text);
                        Check(validated, report.Model.Dimensions, workload.Tokens);
                        report.ValidatedWorkloads.Add(new(workload.Name, Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(workload.Text))),
                            workload.Tokens, validated.TokenCount, validated.Vector.Count, validated.Truncated));
                    }
                    Require(snapshot.SequenceEqual(first.Vector), "Owned result changed after subsequent Run");
                }
                Require(loader.Budget.ActiveSessions == 0 && loader.Budget.ReservedBytes == model.ControlledBytes, "Validation session ledger leak");
                report.ValidationChecks = ["full file length/SHA256", "explicit adapters and exact supported profile", "all three workloads: dimensions, finite values, L2 norm, actual tokens, no truncation", "owned result stability after subsequent runs", "zero final budget/session ledger"];
                if (!options.ValidateOnly)
                    foreach (var workload in Workloads) report.Workloads.Add(Measure(options, loader, model, report.Model.Dimensions, workload));
            }
            report.Status = options.ValidateOnly ? "Validated" : "Measured";
        }
        finally
        {
            report.ControlledHighWaterBytes = loader.Budget.HighWaterBytes;
            report.ReservedAfterBytes = loader.Budget.ReservedBytes; report.ActiveSessionsAfter = loader.Budget.ActiveSessions;
            loader.CpuScheduler.Dispose();
            Require(report.ReservedAfterBytes == 0 && report.ActiveSessionsAfter == 0, $"Final ledger leak: {report.Model.Id}");
        }
    }

    private static WorkloadReport Measure(Options options, ModelLoader loader, LoadedModel model, int dimensions,
        (string Name, string Text, int Tokens) workload)
    {
        List<JevEmbedSession> sessions = [];
        List<Task> workers = [];
        TimingSample[] samples = new TimingSample[checked(options.Sessions * options.Iterations)];
        using CountdownEvent ready = new(options.Sessions);
        using ManualResetEventSlim start = new();
        using CancellationTokenSource cancellation = new();
        try
        {
            for (int i = 0; i < options.Sessions; i++) sessions.Add(model.CreateJevEmbedSession());
            for (int index = 0; index < sessions.Count; index++)
            {
                int worker = index;
                JevEmbedSession session = sessions[index];
                workers.Add(Task.Factory.StartNew(() =>
                {
                    bool signalled = false;
                    try
                    {
                        for (int i = 0; i < options.Warmup; i++) Check(session.Run(workload.Text, cancellation.Token), dimensions, workload.Tokens);
                        ready.Signal(); signalled = true; start.Wait(cancellation.Token);
                        for (int i = 0; i < options.Iterations; i++)
                        {
                            long allocated = GC.GetAllocatedBytesForCurrentThread(), tick = Stopwatch.GetTimestamp();
                            EmbeddingResult result = session.Run(workload.Text, cancellation.Token);
                            long end = Stopwatch.GetTimestamp(), bytes = GC.GetAllocatedBytesForCurrentThread() - allocated;
                            Check(result, dimensions, workload.Tokens);
                            samples[worker * options.Iterations + i] = new(worker, i, (end - tick) * 1000.0 / Stopwatch.Frequency, bytes, result.TokenCount);
                        }
                    }
                    catch { cancellation.Cancel(); throw; }
                    finally { if (!signalled) ready.Signal(); }
                }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default));
            }
            ready.Wait(cancellation.Token);
            using Process process = Process.GetCurrentProcess(); process.Refresh();
            long rssBefore = process.WorkingSet64, controlled = loader.Budget.ReservedBytes;
            TimeSpan cpuBefore = process.TotalProcessorTime;
            long wall = Stopwatch.GetTimestamp(); start.Set();
            Task.WhenAll(workers).GetAwaiter().GetResult();
            double seconds = Stopwatch.GetElapsedTime(wall).TotalSeconds;
            process.Refresh();
            double cpuSeconds = (process.TotalProcessorTime - cpuBefore).TotalSeconds;
            long rssAfter = process.WorkingSet64, privateAfter = process.PrivateMemorySize64, peak = process.PeakWorkingSet64;
            double[] times = samples.Select(s => s.Milliseconds).Order().ToArray();
            double Quantile(double p) => times[(int)Math.Ceiling(times.Length * p) - 1];
            return new(workload.Name, workload.Text, Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(workload.Text))),
                workload.Tokens, samples[0].ActualTokens, dimensions, false, options.Sessions, options.Threads, options.Warmup, options.Iterations,
                seconds, samples.Length / seconds, samples.Sum(s => (long)s.ActualTokens) / seconds,
                Quantile(.5), Quantile(.95), Quantile(.99), samples.Average(s => s.ManagedAllocatedBytes),
                cpuSeconds, controlled, rssBefore, rssAfter,
                privateAfter, peak, loader.CpuScheduler.HighWaterCompute, samples);
        }
        finally
        {
            cancellation.Cancel(); start.Set();
            try { Task.WhenAll(workers).GetAwaiter().GetResult(); }
            finally { foreach (JevEmbedSession session in sessions) session.Dispose(); }
        }
    }

    private static void Check(EmbeddingResult result, int dimensions, int tokens)
    {
        Require(result.Vector.Count == dimensions, "Unexpected vector dimensions");
        Require(result.TokenCount == tokens && !result.Truncated, $"Unexpected token/truncation: {result.TokenCount}/{result.Truncated}, expected {tokens}/false");
        double norm = 0;
        foreach (float value in result.Vector) { Require(float.IsFinite(value), "Nonfinite vector value"); norm += (double)value * value; }
        Require(Math.Abs(norm - 1) < 1e-5, $"Invalid squared L2 norm: {norm:R}");
    }

    private static void ValidateOutput(Options options)
    {
        string root = Path.TrimEndingDirectorySeparator(options.ModelRoot);
        Require(!options.Json.Equals(root, StringComparison.OrdinalIgnoreCase)
            && !options.Json.StartsWith(ChildPrefix(root), StringComparison.OrdinalIgnoreCase),
            "JSON output must be outside the model root");
        Require(!File.Exists(options.Json) && !Directory.Exists(options.Json), $"JSON output already exists; refusing overwrite: {options.Json}");
        RejectExistingReparseAncestors(options.Json);
    }

    private static void AdmitModelPaths(string root, ModelCase[] selected)
    {
        Require(Directory.Exists(root), $"Missing model root: {root}");
        RejectExistingReparseAncestors(root);
        foreach (ModelCase model in selected)
        {
            string path = root;
            foreach (string part in ModelParts(model.RelativePath))
            {
                path = Path.Combine(path, part);
                if (!File.Exists(path) && !Directory.Exists(path)) break;
                Require((File.GetAttributes(path) & FileAttributes.ReparsePoint) == 0, $"Reparse model path: {path}");
            }
        }
    }

    private static string[] ModelParts(string relative)
    {
        Require(!Path.IsPathRooted(relative) && !relative.Contains(':') && !relative.Contains('\0'), "Model path must be relative");
        string[] parts = relative.Split('/');
        Require(parts.All(p => p is not ("" or "." or "..")), "Invalid relative model path");
        return parts;
    }

    private static string ResolveModel(string root, string relative)
    {
        string full = Path.GetFullPath(Path.Combine([root, .. ModelParts(relative)]));
        Require(full.StartsWith(ChildPrefix(root), StringComparison.OrdinalIgnoreCase), "Model path escaped root");
        Require(File.Exists(full), $"Missing model path: {full}");
        RejectExistingReparseAncestors(full);
        return full;
    }

    private static string ChildPrefix(string root) => Path.EndsInDirectorySeparator(root) ? root : root + Path.DirectorySeparatorChar;

    private static void RejectExistingReparseAncestors(string path)
    {
        for (string? current = path; current is not null; current = Path.GetDirectoryName(current))
            if (File.Exists(current) || Directory.Exists(current))
                Require((File.GetAttributes(current) & FileAttributes.ReparsePoint) == 0, $"Reparse path is not allowed: {current}");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidDataException(message);
    }
}
