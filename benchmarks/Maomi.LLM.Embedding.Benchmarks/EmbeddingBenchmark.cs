using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;

namespace Maomi.LLM.Embedding.Benchmarks;

internal static class EmbeddingBenchmark
{
    private static readonly (string Name, string Text, int Tokens)[] Workloads =
    [
        ("short", "hello world", 4),
        ("medium64", string.Join(' ', Enumerable.Repeat("hello", 64)), 66),
        ("max256", string.Join(' ', Enumerable.Repeat("hello", 254)), 256)
    ];
    private static readonly string[] ValidationInputs = ["", "hello world", "你好，世界！", "café İstanbul", "hello [PAD] world", Workloads[2].Text];

    internal static int Run(Options options)
    {
        Require(new FileInfo(options.Manifest).Length <= 1024 * 1024, "Manifest exceeds 1 MiB");
        ModelMatrix matrix = JsonSerializer.Deserialize(File.ReadAllText(options.Manifest), ReportJsonContext.Default.ModelMatrix)
            ?? throw new InvalidDataException("Empty model manifest");
        Require(matrix.SchemaVersion == 1 && matrix.Models is { Length: > 0 and <= 64 }, "Invalid matrix schema/count");
        Require(matrix.Models.All(m => m is not null), "Null model case");
        Require(matrix.Models.Select(m => m.Id).Distinct(StringComparer.Ordinal).Count() == matrix.Models.Length, "Duplicate model id");
        Require(matrix.Models[0].Id == "minilm-l6-v2-f32" && matrix.Models[0].ExpectedSupported, "First matrix entry must be the F32 comparison baseline");
        Require(!options.Json.Equals(options.Manifest, StringComparison.OrdinalIgnoreCase)
            && !options.Json.StartsWith(Path.TrimEndingDirectorySeparator(options.ModelRoot) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)
            && !options.Json.Equals(Path.TrimEndingDirectorySeparator(options.ModelRoot), StringComparison.OrdinalIgnoreCase),
            "JSON output must be outside the model root and differ from the manifest");
        List<ModelReport> reports = [];
        float[][]? f32 = null;
        try
        {
            foreach (ModelCase entry in matrix.Models)
            {
                Require(!string.IsNullOrWhiteSpace(entry.Id) && entry.Bytes > 0 && entry.Sha256 is { Length: 64 }
                    && entry.Sha256.All(Uri.IsHexDigit), "Invalid model identity/length/hash");
                Require(double.IsFinite(entry.MinimumF32Cosine) && entry.MinimumF32Cosine is >= 0 and <= 1, "Invalid cosine gate");
                Require(entry.ExpectedSupported ? entry.ExpectedError is null && entry.MinimumF32Cosine > 0 :
                    Enum.TryParse<EngineError>(entry.ExpectedError, out var code) && Enum.IsDefined(code), "Invalid expected support/error");
                ModelReport report = new() { Model = entry };
                reports.Add(report);
                try { TestModel(options, entry, report, ref f32); }
                catch (Exception error)
                {
                    report.Status = "Failed";
                    report.Issues = [.. report.Issues, error.Message];
                    throw;
                }
                Console.WriteLine($"{report.Status} {entry.Id}: format={report.Format}, profile={report.Profile ?? "none"}, actual={report.ActualMode}/FMA={report.Fma}; load={report.LoadMs:F2}ms, first={report.FirstInferenceMs:F2}ms, ledgerAfter={report.ReservedAfterBytes}");
                foreach (WorkloadReport workload in report.Workloads)
                    Console.WriteLine($"  {workload.Name} tokens={workload.Tokens}: p50/p95/p99={workload.P50Ms:F3}/{workload.P95Ms:F3}/{workload.P99Ms:F3}ms, {workload.RequestsPerSecond:F2}req/s, allocated={workload.ManagedBytesPerRun:F0}B/run");
            }
        }
        finally
        {
            RunReport report = new(DateTime.UtcNow.ToString("O"), RuntimeInformation.FrameworkDescription,
                RuntimeInformation.OSDescription, RuntimeInformation.ProcessArchitecture.ToString(),
                Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER") ?? "unknown", Environment.ProcessorCount,
                Environment.GetEnvironmentVariable("DOTNET_TieredCompilation") ?? "default",
                Environment.GetEnvironmentVariable("DOTNET_TieredPGO") ?? "default", Stopwatch.Frequency, options,
                "CPU public MiniLmEmbeddingSession.Run including tokenization, Core tasks and owned result; FMA disabled. SHA verification warms OS cache. Load/first are process-order samples, not disk-cold. Aggregate managedBytesPerRun uses process-wide allocation deltas across the timed barrier, including Core worker allocations and bounded harness overhead; raw sample managedAllocatedBytes counts only the caller thread and is not full inference allocation after migration. Load/first allocation fields also use process-wide deltas. Percentiles use nearest-rank raw latencies; small tails are descriptive. Controlled reservations are policy accounting, not RSS. RSS/private bytes and CPU time are whole-process context. Independent quality is in RealModel tests. Expected rejection is not inference support.",
                reports.ToArray());
            Directory.CreateDirectory(Path.GetDirectoryName(options.Json)!);
            File.WriteAllText(options.Json, JsonSerializer.Serialize(report, ReportJsonContext.Default.RunReport));
        }
        return 0;
    }

    private static void TestModel(Options options, ModelCase entry, ModelReport report, ref float[][]? f32)
    {
        string path = Resolve(options.ModelRoot, entry.Path);
        long tick = Stopwatch.GetTimestamp();
        Require(new FileInfo(path).Length == entry.Bytes, $"Length mismatch: {path}");
        using (FileStream stream = File.OpenRead(path))
            Require(Convert.ToHexStringLower(SHA256.HashData(stream)).Equals(entry.Sha256, StringComparison.OrdinalIgnoreCase), $"SHA256 mismatch: {path}");
        report.VerificationMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
        ModelLoader loader = new(new()
        {
            MaxControlledBytes = 1024L * 1024 * 1024, MaxSessions = 16, MaxCpuConcurrency = options.Threads,
            CpuKernels = new() { Mode = options.Mode, Fma = Maomi.LLM.Runtime.Execution.FmaMode.Disabled }
        }, adapters: new ModelAdapterRegistry(MiniLmEmbeddingRuntime.Adapter));
        try
        {
            report.ActualMode = loader.Kernels.Mode.ToString(); report.Fma = loader.Kernels.UsesFma;
            tick = Stopwatch.GetTimestamp();
            ModelDescriptor descriptor = loader.Inspect(path);
            report.InspectMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            report.Format = descriptor.Capability.Format.ToString();
            report.RuntimeArchitecture = descriptor.Architecture; report.Profile = descriptor.Profile;
            report.Issues = descriptor.Capability.Issues.Select(i => $"{i.Code}: {i.ObjectName}: {i.Message}").ToArray();
            Require(loader.Budget.ReservedBytes == 0, "Inspect reservation leak");
            bool supported = descriptor.Capability.Compute == SupportStatus.Supported;
            Require(supported == entry.ExpectedSupported, $"Unexpected Inspect support: {entry.Id}");
            if (!supported)
            {
                EngineError expected = Enum.Parse<EngineError>(entry.ExpectedError!);
                Require(descriptor.Capability.Issues.Any(i => i.Code == expected), $"Missing Inspect diagnostic {expected}");
                ExpectEngine(() => { using LoadedModel unexpected = loader.Load(path); }, expected);
                report.ValidationChecks = ["SHA256/length", "Inspect rejection", "Load rejection with expected EngineError", "zero reservation/session after rejection"];
                report.Status = "ExpectedRejection";
                return;
            }
            long loadAllocated = GC.GetTotalAllocatedBytes(true);
            tick = Stopwatch.GetTimestamp();
            using LoadedModel model = loader.Load(path);
            report.LoadMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            report.LoadManagedBytes = GC.GetTotalAllocatedBytes(true) - loadAllocated;
            report.ModelControlledBytes = model.ControlledBytes;
            tick = Stopwatch.GetTimestamp();
            using (MiniLmEmbeddingSession session = model.CreateMiniLmEmbeddingSession())
            {
                report.SessionCreationMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                long firstAllocated = GC.GetTotalAllocatedBytes(true);
                tick = Stopwatch.GetTimestamp(); EmbeddingResult first = session.Run("hello world");
                report.FirstInferenceMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                report.FirstManagedBytes = GC.GetTotalAllocatedBytes(true) - firstAllocated;
                Check(first, 4, false);
                float[] saved = first.Vector.ToArray();
                float[][] vectors = ValidationInputs.Select(input => session.Run(input)).Select(result =>
                {
                    Check(result); return result.Vector.ToArray();
                }).ToArray();
                Check(session.Run(""), 2, false);
                Check(session.Run(Workloads[2].Text), 256, false);
                Check(session.Run(Workloads[2].Text + " hello"), 256, true);
                using CancellationTokenSource cancellation = new(); cancellation.Cancel();
                bool cancelled = false;
                try { session.Run("hello world", cancellation.Token); }
                catch (OperationCanceledException) { cancelled = true; }
                Require(cancelled, "Pre-cancelled Run produced a result");
                Check(session.Run("hello world"), 4, false);
                Require(saved.SequenceEqual(first.Vector), "Owned result changed after subsequent Run");
                if (f32 is null) f32 = vectors;
                float[][] baseline = f32;
                report.MinimumF32Cosine = vectors.Select((v, i) => Cosine(v, baseline[i])).Min();
                Require(report.MinimumF32Cosine >= entry.MinimumF32Cosine, $"Precision cosine gate failed: {entry.Id}");
            }
            using (MiniLmEmbeddingSession strict = model.CreateMiniLmEmbeddingSession(new() { RejectTruncation = true }))
            {
                ExpectEngine(() => strict.Run(Workloads[2].Text + " hello"), EngineError.InputLimitExceeded);
                Check(strict.Run("hello world"), 4, false);
            }
            Require(loader.Budget.ActiveSessions == 0 && loader.Budget.ReservedBytes == model.ControlledBytes, "Validation session leak");
            report.ValidationChecks = ["SHA256/length", "Embedding-only adapter Inspect/Load", "384 finite L2-normalized components",
                "empty/multilingual/accent/literal PAD", "256-token boundary and truncation", "strict rejection/recovery",
                "pre-cancellation/recovery", "owned snapshot stability", "same-mode F32 precision cosine", "zero final reservation/session"];
            if (!options.ValidateOnly)
                report.Workloads = Workloads.Select(workload => Measure(options, loader, model, workload)).ToArray();
            report.Status = "SupportedAndValidated";
        }
        catch
        {
            report.Status = "Failed";
            throw;
        }
        finally
        {
            report.ControlledHighWaterBytes = loader.Budget.HighWaterBytes;
            report.ReservedAfterBytes = loader.Budget.ReservedBytes;
            report.ActiveSessionsAfter = loader.Budget.ActiveSessions;
            loader.CpuScheduler.Dispose();
            Require(report.ReservedAfterBytes == 0 && report.ActiveSessionsAfter == 0, $"Final ledger leak: {entry.Id}");
        }
    }

    private static WorkloadReport Measure(Options options, ModelLoader loader, LoadedModel model, (string Name, string Text, int Tokens) workload)
    {
        List<MiniLmEmbeddingSession> sessions = [];
        using CountdownEvent ready = new(options.Sessions);
        using ManualResetEventSlim start = new();
        using CancellationTokenSource cancellation = new();
        List<Task<TimingSample[]>> tasks = [];
        try
        {
            for (int i = 0; i < options.Sessions; i++) sessions.Add(model.CreateMiniLmEmbeddingSession());
            foreach (MiniLmEmbeddingSession session in sessions)
                tasks.Add(Task.Factory.StartNew(() =>
                {
                    bool signalled = false;
                    try
                    {
                        TimingSample[] samples = new TimingSample[options.Iterations];
                        for (int i = 0; i < options.Warmup; i++) Check(session.Run(workload.Text, cancellation.Token), workload.Tokens, false);
                        ready.Signal(); signalled = true; start.Wait(cancellation.Token);
                        for (int i = 0; i < samples.Length; i++)
                        {
                            long allocated = GC.GetAllocatedBytesForCurrentThread(), tick = Stopwatch.GetTimestamp();
                            EmbeddingResult result = session.Run(workload.Text, cancellation.Token);
                            double ms = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                            long bytes = GC.GetAllocatedBytesForCurrentThread() - allocated;
                            Check(result, workload.Tokens, false);
                            samples[i] = new(ms, bytes);
                        }
                        return samples;
                    }
                    catch { cancellation.Cancel(); throw; }
                    finally { if (!signalled) ready.Signal(); }
                }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default));
            if (!ready.Wait(TimeSpan.FromMinutes(5))) throw new TimeoutException("Benchmark warmup timed out");
            cancellation.Token.ThrowIfCancellationRequested();
            using Process process = Process.GetCurrentProcess(); process.Refresh();
            long before = process.WorkingSet64, controlled = loader.Budget.ReservedBytes;
            TimeSpan cpu = process.TotalProcessorTime;
            long totalAllocated = GC.GetTotalAllocatedBytes(true);
            long wall = Stopwatch.GetTimestamp(); start.Set();
            Task.WhenAll(tasks).GetAwaiter().GetResult();
            double seconds = Stopwatch.GetElapsedTime(wall).TotalSeconds;
            long allThreadBytes = GC.GetTotalAllocatedBytes(true) - totalAllocated;
            process.Refresh();
            TimingSample[] samples = tasks.SelectMany(task => task.Result).ToArray();
            double[] times = samples.Select(s => s.Milliseconds).Order().ToArray();
            double Quantile(double p) => times[(int)Math.Ceiling(times.Length * p) - 1];
            string inputSha = Convert.ToHexStringLower(SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(workload.Text)));
            return new(workload.Name, inputSha, workload.Tokens, options.Sessions, options.Threads, options.Warmup, options.Iterations,
                seconds, samples.Length / seconds, samples.Length * workload.Tokens / seconds, Quantile(.5), Quantile(.95), Quantile(.99),
                (double)allThreadBytes / samples.Length, (process.TotalProcessorTime - cpu).TotalSeconds, controlled,
                before, process.WorkingSet64, process.PrivateMemorySize64, loader.CpuScheduler.HighWaterCompute, samples);
        }
        finally
        {
            cancellation.Cancel(); start.Set();
            try { Task.WhenAll(tasks).GetAwaiter().GetResult(); }
            finally { foreach (MiniLmEmbeddingSession session in sessions) session.Dispose(); }
        }
    }

    private static string Resolve(string root, string relative)
    {
        Require(!string.IsNullOrWhiteSpace(relative) && !Path.IsPathRooted(relative) && !relative.Contains(':') && !relative.Contains('\0'), "Model path must be relative");
        string[] parts = relative.Replace('\\', '/').Split('/');
        Require(parts.All(part => part is not ("" or "." or "..")), "Model path traversal/empty segment");
        string path = Path.GetFullPath(root);
        Require(Directory.Exists(path), $"Missing model root: {path}");
        Require((File.GetAttributes(path) & FileAttributes.ReparsePoint) == 0, "Reparse model root");
        foreach (string part in parts)
        {
            path = Path.Combine(path, part);
            Require((File.GetAttributes(path) & FileAttributes.ReparsePoint) == 0, $"Reparse model path: {path}");
        }
        return path;
    }
    private static void Check(EmbeddingResult result, int? tokens = null, bool? truncated = null)
    {
        Require(result.Vector.Count == 384 && result.Vector.All(float.IsFinite), "Invalid embedding shape/value");
        Require(result.TokenCount is >= 2 and <= 256, "Invalid token count");
        if (tokens.HasValue) Require(result.TokenCount == tokens, "Unexpected token count");
        if (truncated.HasValue) Require(result.Truncated == truncated, "Unexpected truncation");
        double norm = result.Vector.Sum(v => (double)v * v);
        Require(Math.Abs(norm - 1) < 1e-5, "Embedding is not normalized");
    }
    private static double Cosine(float[] a, float[] b)
    {
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < a.Length; i++) { dot += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i]; }
        double cosine = dot / Math.Sqrt(na * nb);
        Require(double.IsFinite(cosine), "Nonfinite cosine"); return Math.Min(1, cosine);
    }
    private static void ExpectEngine(Action action, EngineError code)
    {
        try { action(); } catch (EngineException error) when (error.Code == code) { return; }
        throw new InvalidDataException($"Expected EngineError.{code}");
    }
    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidDataException(message);
    }
}
