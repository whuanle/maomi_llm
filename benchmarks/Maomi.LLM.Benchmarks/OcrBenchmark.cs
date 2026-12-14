using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Benchmarks;

internal static class OcrBenchmark
{
    internal static Dictionary<string, string> Options(string[] args, params string[] allowed)
    {
        if (args.Length % 2 != 0) throw new ArgumentException("Each OCR option needs one value.");
        Dictionary<string, string> result = new(StringComparer.Ordinal);
        for (int i = 0; i < args.Length; i += 2)
            if (!allowed.Contains(args[i]) || string.IsNullOrWhiteSpace(args[i + 1]) || args[i + 1].StartsWith("--", StringComparison.Ordinal) || !result.TryAdd(args[i], args[i + 1]))
                throw new ArgumentException($"Unknown, empty or duplicate OCR option: {args[i]}");
        return result;
    }

    internal static string Required(Dictionary<string, string> o, string key) => o.GetValueOrDefault(key) ?? throw new ArgumentException($"Required OCR option: {key}");
    private static int Bound(Dictionary<string, string> o, string key, int fallback, int minimum, int maximum) =>
        !o.TryGetValue(key, out string? value) ? fallback : int.TryParse(value, out int number) && number >= minimum && number <= maximum ? number : throw new ArgumentException($"Invalid OCR option: {key} ({minimum}..{maximum})");

    internal static ModelLoader Loader(int threads = 1, int sessions = 1, CpuKernelMode mode = CpuKernelMode.Auto) => new(
        new EngineOptions { MaxControlledBytes = 512L * 1024 * 1024, MaxCpuConcurrency = threads, MaxSessions = sessions,
            CpuKernels = new() { Mode = mode, Fma = mode == CpuKernelMode.Scalar ? FmaMode.Disabled : FmaMode.Auto } },
        adapters: new ModelAdapterRegistry(PpOcrV4Runtime.Adapter));

    internal static string Hash(string path)
    {
        using FileStream input = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(input));
    }

    internal static string Child(string root, string relative)
    {
        string normalized = relative.Replace('\\', '/');
        if (Path.IsPathRooted(relative) || normalized.Contains(':') || normalized.Split('/').Any(p => p is "" or "." or ".."))
            throw new ArgumentException("Invalid relative OCR asset path.");
        string fullRoot = Path.GetFullPath(root), path = fullRoot;
        foreach (string part in normalized.Split('/'))
        {
            path = Path.Combine(path, part);
            if ((File.Exists(path) || Directory.Exists(path)) && (File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0)
                throw new ArgumentException("OCR asset reparse paths are not allowed.");
        }
        return path;
    }

    internal static void Write(string path, string json)
    {
        string full = Path.GetFullPath(path);
        Directory.CreateDirectory(Path.GetDirectoryName(full)!);
        File.WriteAllText(full, json);
    }

    internal static int Run(string[] args)
    {
        var o = Options(args, "--ocr-model", "--fixtures", "--json", "--iterations", "--warmup", "--threads", "--sessions", "--mode", "--quality", "--execution");
        string execution = o.GetValueOrDefault("--execution", "inference");
        if (execution is not ("sync" or "inference")) throw new ArgumentException("Invalid OCR --execution (sync|inference).");
        string modelPath = Path.GetFullPath(Required(o, "--ocr-model")), output = Required(o, "--json");
        int iterations = Bound(o, "--iterations", 30, 1, 10000), warmup = Bound(o, "--warmup", 3, 0, 1000),
            threads = Bound(o, "--threads", 1, 1, 64), workers = Bound(o, "--sessions", 1, 1, 64);
        CpuKernelMode mode = o.GetValueOrDefault("--mode", "auto") switch
        { "auto" => CpuKernelMode.Auto, "scalar" => CpuKernelMode.Scalar, "avx2" => CpuKernelMode.Avx2, _ => throw new ArgumentException("Invalid OCR --mode.") };
        bool fullQuality = o.GetValueOrDefault("--quality", "full") switch
        { "full" => true, "smoke" => false, _ => throw new ArgumentException("Invalid OCR --quality (full|smoke).") };
        string fixtures = Path.GetFullPath(o.GetValueOrDefault("--fixtures", "tests/fixtures/real-models/ocr"));
        string manifestPath = Path.Combine(fixtures, "manifest.json");
        List<OcrImage> images = ReadImages(fixtures, manifestPath);
        string modelHash = Hash(modelPath), manifestHash = Hash(manifestPath);
        ModelLoader loader = Loader(threads, workers, mode);
        LoadedModel? loaded = null;
        List<PpOcrV4RecSession> sessions = [];
        InferenceRuntime? inference = null;
        List<InferenceSession<PpOcrV4ImageSnapshot, OcrRecResult>> taskSessions = [];
        try
        {
            long tick = Stopwatch.GetTimestamp();
            loaded = loader.Load(modelPath);
            double loadMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            long resident = loader.Budget.ReservedBytes;
            tick = Stopwatch.GetTimestamp();
            if (execution == "inference")
            {
                inference = new(loader.Budget, new() { WorkerCount = workers, MaxSessions = workers, MaxQueuedTasks = 0,
                    MaxTerminalRecords = 0, MaxRetainedInputBytes = checked(16L * 1024 * 1024 * workers + 128L * workers) });
                for (int i = 0; i < workers; i++) taskSessions.Add(inference.CreatePpOcrV4RecSession(loaded));
            }
            else for (int i = 0; i < workers; i++) sessions.Add(loaded.CreatePpOcrV4RecSession());
            double createMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            long withSessions = loader.Budget.ReservedBytes;
            OcrRecResult Run(int worker, OcrImage image)
            {
                var view = new ImageView(image.Pixels, image.Width, image.Height, image.Stride, image.Format);
                if (execution == "sync") return sessions[worker].Run(in view);
                // Include caller-owned snapshot creation in request latency/allocation, rather than hiding it in setup.
                var snapshot = PpOcrV4ImageSnapshot.CopyFrom(in view);
                var completion = taskSessions[worker].Submit(snapshot).Completion.GetAwaiter().GetResult();
                if (completion.Status != InferenceTaskStatus.Completed || completion.Output is null)
                    throw new InvalidDataException($"OCR task failed: {completion.Error}");
                return completion.Output;
            }
            tick = Stopwatch.GetTimestamp();
            OcrRecResult first = Run(0, images[0]);
            double firstMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            List<OcrPrediction> predictions = [];
            foreach (OcrImage image in fullQuality ? images : images.Take(1))
            {
                OcrRecResult actual = predictions.Count == 0 ? first : Run(0, image);
                if (!float.IsFinite(actual.MeanConfidence)) throw new InvalidDataException("Nonfinite OCR confidence.");
                predictions.Add(new(image.Key, image.Format.ToString(), image.Width, image.Height, image.Truth,
                    actual.Text, actual.MeanConfidence, Distance(image.Truth, actual.Text), image.Sha256));
            }
            Console.WriteLine($"OCR {mode} cpu={threads} sessions={workers}: loaded {loadMs:F2}ms; first {firstMs:F2}ms; quality cases={predictions.Count}; starting warm measurements");
            // Every session reaches compute before the measured simultaneous phase.
            for (int worker = 0; worker < workers; worker++)
                for (int n = 0; n < warmup; n++) _ = Run(worker, images[0]);
            double[][] timings = Enumerable.Range(0, workers).Select(_ => new double[iterations]).ToArray();
            long[] checksums = new long[workers];
            using CountdownEvent ready = new(workers);
            using ManualResetEventSlim start = new(false);
            // Dedicated callers prevent ThreadPool starvation from skewing shared-scheduler tests.
            Task[] jobs = Enumerable.Range(0, workers).Select(worker => Task.Factory.StartNew(() =>
            {
                ready.Signal(); start.Wait();
                for (int n = 0; n < iterations; n++)
                {
                    long t = Stopwatch.GetTimestamp(); OcrRecResult result = Run(worker, images[0]);
                    timings[worker][n] = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
                    if (result.Text != first.Text) throw new InvalidDataException("Concurrent OCR result drift.");
                    checksums[worker] += result.CharacterIds.Sum(id => (long)id);
                }
            }, CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default)).ToArray();
            ready.Wait();
            using Process process = Process.GetCurrentProcess(); process.Refresh();
            TimeSpan cpu = process.TotalProcessorTime;
            long allocation = GC.GetTotalAllocatedBytes(true);
            tick = Stopwatch.GetTimestamp(); start.Set();
            Task.WhenAll(jobs).GetAwaiter().GetResult();
            double elapsed = Stopwatch.GetElapsedTime(tick).TotalSeconds;
            long allocated = GC.GetTotalAllocatedBytes(true) - allocation;
            process.Refresh();
            double cpuSeconds = (process.TotalProcessorTime - cpu).TotalSeconds;
            double[] raw = timings.SelectMany(t => t).ToArray(), sorted = raw.Order().ToArray();
            double Percentile(double p) => sorted[Math.Clamp((int)Math.Ceiling(sorted.Length * p) - 1, 0, sorted.Length - 1)];
            string profile = loaded.Descriptor.Profile!;
            foreach (var session in sessions) session.Dispose(); sessions.Clear();
            inference?.DisposeAsync().AsTask().GetAwaiter().GetResult();
            taskSessions.Clear(); loaded.Dispose(); loaded = null;
            Clean(loader);
            int edits = predictions.Sum(p => p.Edits), characters = predictions.Sum(p => p.Truth.EnumerateRunes().Count());
            OcrBenchReport report = new(DateTimeOffset.UtcNow.ToString("O"), RuntimeInformation.FrameworkDescription,
                RuntimeInformation.OSDescription, Environment.ProcessorCount, modelPath, modelHash, new FileInfo(modelPath).Length,
                profile, execution, manifestPath, manifestHash, mode.ToString(), loader.Kernels.Mode.ToString(), "Scalar", threads, workers,
                iterations, warmup, loadMs, createMs, firstMs, raw.Length, elapsed, raw.Length / elapsed,
                Percentile(.5), Percentile(.95), Percentile(.99), raw, allocated, allocated / (double)raw.Length,
                cpuSeconds, process.WorkingSet64, process.PeakWorkingSet64, process.PrivateMemorySize64,
                resident, withSessions, loader.Budget.HighWaterBytes, loader.CpuScheduler.HighWaterCompute,
                loader.Budget.ReservedBytes, loader.Budget.ActiveSessions, loader.CpuScheduler.ActiveCompute,
                predictions.Count, edits, characters, edits / (double)characters, predictions.Count(p => p.Edits == 0),
                checksums.Sum(), predictions.ToArray(),
                "CPU/BCL OCR includes resize, normalization, all graph nodes and CTC. execution=inference additionally includes snapshot copy, Core admission and Completion; sync uses borrowed legacy Run. Inference session creation includes runtime metadata; scratch is allocated at first execution and reused per worker. Fixed-input warm timing uses the first manifest line. --quality full (default) covers every line/format, counting both formats separately; --quality smoke checks only the timed first line. --threads limits concurrent requests, not intra-graph parallelism. Graph kernels currently scalar regardless of prepared dispatch. Hashing precedes Load and warms OS cache; first inference is first Run on a fresh process/model, not an evicted-cache measurement. Tail percentiles use nearest rank; small sample tails are descriptive. Process memory includes CLR, pixels and benchmark storage, not just model. Controlled ledger is not RSS. Synthetic horizontal lines do not establish page/scanned accuracy. Shared development workloads may compete for CPU; these measurements do not establish isolated capacity or stable speedup.");
            Write(output, JsonSerializer.Serialize(report, OcrJsonContext.Default.OcrBenchReport));
            Console.WriteLine($"OCR {mode} cpu={threads} sessions={workers}: load={loadMs:F2}ms first={firstMs:F2}ms p50/p95/p99={report.P50Ms:F2}/{report.P95Ms:F2}/{report.P99Ms:F2}ms {report.ThroughputPerSecond:F2} lines/s CER={report.Cer:P2} cleanup=0");
            return 0;
        }
        finally
        {
            foreach (var session in sessions) session.Dispose();
            inference?.DisposeAsync().AsTask().GetAwaiter().GetResult();
            loaded?.Dispose(); loader.CpuScheduler.Dispose();
            Clean(loader);
        }
    }

    internal static void Clean(ModelLoader loader)
    {
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || loader.CpuScheduler.ActiveCompute != 0)
            throw new InvalidDataException("OCR model/session/compute cleanup leaked.");
    }

    private static List<OcrImage> ReadImages(string root, string manifest)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(manifest));
        List<OcrImage> images = [];
        foreach (var item in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            string key = item.GetProperty("key").GetString()!;
            if (!key.StartsWith("line-", StringComparison.Ordinal)) continue;
            string path = Child(root, item.GetProperty("path").GetString()!), hash = item.GetProperty("sha256").GetString()!;
            if (new FileInfo(path).Length != item.GetProperty("bytes").GetInt64() || Hash(path) != hash)
                throw new InvalidDataException($"OCR pixel length/SHA256 mismatch: {path}");
            ImagePixelFormat format = item.GetProperty("pixel_format").GetString() switch
            { "Gray8" => ImagePixelFormat.Gray8, "RGB24" => ImagePixelFormat.Rgb24, _ => throw new InvalidDataException("Unknown OCR pixel format.") };
            images.Add(new(key, File.ReadAllBytes(path), item.GetProperty("width").GetInt32(), item.GetProperty("height").GetInt32(),
                item.GetProperty("stride_bytes").GetInt32(), format, item.GetProperty("truth").GetProperty("text").GetString()!, hash));
            if (images.Count > 1024) throw new InvalidDataException("OCR case limit exceeded.");
        }
        if (images.Count == 0) throw new InvalidDataException("No OCR line cases in manifest.");
        return images;
    }

    private static int Distance(string truth, string actual)
    {
        Rune[] a = truth.EnumerateRunes().ToArray(), b = actual.EnumerateRunes().ToArray();
        int[] row = Enumerable.Range(0, b.Length + 1).ToArray();
        for (int i = 1; i <= a.Length; i++)
        {
            int previous = row[0]; row[0] = i;
            for (int j = 1; j <= b.Length; j++)
            { int old = row[j]; row[j] = Math.Min(Math.Min(row[j] + 1, row[j - 1] + 1), previous + (a[i - 1] == b[j - 1] ? 0 : 1)); previous = old; }
        }
        return row[^1];
    }
}

internal sealed record OcrImage(string Key, byte[] Pixels, int Width, int Height, int Stride, ImagePixelFormat Format, string Truth, string Sha256);
internal sealed record OcrPrediction(string Key, string Format, int Width, int Height, string Truth, string Prediction, float Confidence, int Edits, string PixelSha256);
internal sealed record OcrBenchReport(string TimestampUtc, string Framework, string Os, int ProcessorCount,
    string Model, string ModelSha256, long ModelBytes, string Profile, string Execution, string Manifest, string ManifestSha256,
    string RequestedMode, string PreparedDispatch, string OcrMath, int Threads, int Sessions, int IterationsPerSession, int WarmupPerSession,
    double LoadMs, double SessionCreateMs, double FirstInferenceMs, int Samples, double ElapsedSeconds, double ThroughputPerSecond,
    double P50Ms, double P95Ms, double P99Ms, double[] LatenciesMs, long ManagedAllocatedBytes, double ManagedBytesPerRequest,
    double CpuSeconds, long WorkingSetBytes, long PeakWorkingSetBytes, long PrivateBytes,
    long ModelResidentBytes, long ModelAndSessionsBytes, long ControlledHighWaterBytes, int CpuHighWater,
    long ReservedAfterDispose, int ActiveSessionsAfterDispose, int ActiveComputeAfterDispose,
    int QualityCases, int Edits, int TruthCharacters, double Cer, int Exact, long Checksum, OcrPrediction[] Predictions, string Notes);

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase, WriteIndented = true)]
[JsonSerializable(typeof(OcrBenchReport))]
[JsonSerializable(typeof(OcrCompatibilityReport))]
internal partial class OcrJsonContext : JsonSerializerContext;
