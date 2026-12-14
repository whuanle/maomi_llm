using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Benchmarks;

internal static class OcrCompatibility
{
    internal static int Run(string[] args)
    {
        var o = OcrBenchmark.Options(args, "--ocr-catalog", "--model-root", "--json", "--require-executable");
        string catalog = Path.GetFullPath(OcrBenchmark.Required(o, "--ocr-catalog")), output = OcrBenchmark.Required(o, "--json");
        bool strict = o.TryGetValue("--require-executable", out string? text) &&
            (bool.TryParse(text, out bool value) ? value : throw new ArgumentException("--require-executable must be true or false."));
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllBytes(catalog));
        string root = Path.GetFullPath(o.GetValueOrDefault("--model-root") ?? doc.RootElement.GetProperty("root").GetString()!);
        List<OcrCompatibilityResult> results = [];
        foreach (var model in doc.RootElement.GetProperty("models").EnumerateArray())
        {
            if (model.GetProperty("task").GetString() != "ocr") continue;
            string id = model.GetProperty("id").GetString()!, folder = OcrBenchmark.Child(root, id);
            List<string> issues = [], weights = [];
            foreach (var file in model.GetProperty("files").EnumerateArray())
            {
                string name = file.GetProperty("file").GetString()!, path = OcrBenchmark.Child(folder, name);
                try
                {
                    if (!File.Exists(path) || new FileInfo(path).Length != file.GetProperty("bytes").GetInt64())
                        throw new InvalidDataException("Missing file or size mismatch.");
                    if (file.TryGetProperty("sha256", out var sha) && sha.ValueKind == JsonValueKind.String)
                    { if (OcrBenchmark.Hash(path) != sha.GetString()) throw new InvalidDataException("SHA256 mismatch."); }
                    else if (file.TryGetProperty("gitBlobSha1", out var blob) && blob.ValueKind == JsonValueKind.String)
                    {
                        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA1);
                        using var input = File.OpenRead(path);
                        hash.AppendData(Encoding.UTF8.GetBytes($"blob {input.Length}\0"));
                        byte[] buffer = new byte[65536]; int count;
                        while ((count = input.Read(buffer)) > 0) hash.AppendData(buffer.AsSpan(0, count));
                        if (Convert.ToHexStringLower(hash.GetHashAndReset()) != blob.GetString()) throw new InvalidDataException("Git blob SHA mismatch.");
                    }
                    else throw new InvalidDataException("Missing trusted hash.");
                }
                catch (Exception error) when (error is IOException or InvalidDataException or UnauthorizedAccessException)
                { issues.Add($"{name}: {error.Message}"); }
                if (name.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || name.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || name.EndsWith(".pdiparams", StringComparison.OrdinalIgnoreCase)) weights.Add(path);
            }
            if (weights.Count == 0) issues.Add("No checkpoint weights.");
            if (issues.Count != 0)
                results.Add(new(id, model.GetProperty("format").GetString()!, "invalid", "NotEvaluated", [], null, null, 0, issues.ToArray()));
            else
            {
                List<OcrLoadAttempt> attempts = [];
                foreach (string path in weights)
                {
                    ModelLoader loader = OcrBenchmark.Loader();
                    try
                    {
                        var descriptor = loader.Inspect(path);
                        bool success = false; string? errorCode = null, message = null;
                        double? loadMs = null, firstMs = null;
                        try
                        {
                            long tick = Stopwatch.GetTimestamp();
                            using var loaded = loader.Load(path);
                            double measuredLoad = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                            var runtime = new InferenceRuntime(loader.Budget, new() { MaxSessions = 1, MaxQueuedTasks = 0, MaxTerminalRecords = 0 });
                            try
                            {
                            var session = runtime.CreatePpOcrV4RecSession(loaded);
                            byte[] pixels = Enumerable.Repeat((byte)255, 48 * 320).ToArray();
                            var view = new ImageView(pixels, 320, 48, 320, ImagePixelFormat.Gray8);
                            tick = Stopwatch.GetTimestamp();
                            var snapshot = PpOcrV4ImageSnapshot.CopyFrom(in view);
                            var result = session.Submit(snapshot).Completion.GetAwaiter().GetResult();
                            if (result.Status != InferenceTaskStatus.Completed || result.Output is null)
                                throw new InvalidDataException($"OCR compatibility task failed: {result.Error}");
                            firstMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                            loadMs = measuredLoad; success = true;
                            }
                            finally { runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
                        }
                        catch (EngineException error) { errorCode = error.Code.ToString(); message = error.Message; }
                        OcrBenchmark.Clean(loader);
                        attempts.Add(new(path, descriptor.Capability.Format.ToString(), descriptor.Architecture, descriptor.Profile,
                            success, loadMs, firstMs, errorCode, message, loader.Budget.ReservedBytes));
                    }
                    finally { loader.CpuScheduler.Dispose(); OcrBenchmark.Clean(loader); }
                }
                bool supported = attempts.All(a => a.LoadAndRunSucceeded);
                results.Add(new(id, model.GetProperty("format").GetString()!, "verified", supported ? "Supported" : "Unsupported",
                    attempts.ToArray(), supported ? attempts.Sum(a => a.LoadMs) : null, supported ? attempts.Sum(a => a.FirstInferenceMs) : null, 0,
                    supported ? [] : ["The OCR-only native loader cannot execute this source checkpoint. A compatible offline export and architecture-specific C# implementation are required; changing the file extension is insufficient."]));
            }
            Console.WriteLine($"OCR compatibility {id}: assets={results[^1].AssetStatus} compute={results[^1].Status}");
        }
        if (results.Count == 0) throw new ArgumentException("No OCR models in catalog.");
        var report = new OcrCompatibilityReport(DateTimeOffset.UtcNow.ToString("O"), catalog, OcrBenchmark.Hash(catalog), root,
            "Each pinned OCR asset is verified; actual Inspect AND Load are attempted using only PpOcrV4Runtime.Adapter. Foreign-container errors do not imply exported architectures are supported. Rejected-load duration is not an inference/load performance score. Blank-image smoke for any admitted model is not a quality evaluation. Results are sequential in one process; use --ocr-model for isolated-process performance.",
            results.All(r => r.Status == "Supported"), results.ToArray());
        OcrBenchmark.Write(output, JsonSerializer.Serialize(report, OcrJsonContext.Default.OcrCompatibilityReport));
        return results.Any(r => r.AssetStatus != "verified") ? 1 : strict && !report.AllModelsExecutable ? 3 : 0;
    }
}

internal sealed record OcrLoadAttempt(string Path, string ContainerStatus, string? Architecture, string? Profile,
    bool LoadAndRunSucceeded, double? LoadMs, double? FirstInferenceMs, string? ErrorCode, string? Error, long ReservedAfterDispose);
internal sealed record OcrCompatibilityResult(string Id, string SourceFormat, string AssetStatus, string Status,
    OcrLoadAttempt[] Attempts, double? LoadMs, double? FirstInferenceMs, long ReservedAfterDispose, string[] Issues);
internal sealed record OcrCompatibilityReport(string TimestampUtc, string Catalog, string CatalogSha256, string ModelRoot,
    string Notes, bool AllModelsExecutable, OcrCompatibilityResult[] Results);
