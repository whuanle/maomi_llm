using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Models.Translation.Marian;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Formats.Gguf;

namespace Maomi.LLM.Benchmarks;

// One process per catalog component. Never count a directory/header probe as a
// successful model load. External reference runtimes belong to offline tools.
internal static class CatalogBenchmark
{
    internal static int Run(string[] args)
    {
        if (args.Length % 2 != 0) throw new ArgumentException("Each option needs one value.");
        Dictionary<string, string> options = new(StringComparer.Ordinal);
        for (int i = 0; i < args.Length; i += 2)
        {
            if (args[i] is not ("--catalog" or "--catalog-worker" or "--model-root" or "--json" or "--id" or "--require-executable") || !options.TryAdd(args[i], args[i + 1]))
                throw new ArgumentException("Unknown or duplicate catalog option.");
        }
        bool worker = options.TryGetValue("--catalog-worker", out string? catalog);
        if (!worker && !options.TryGetValue("--catalog", out catalog)) throw new ArgumentException("Catalog path is required.");
        if (!options.TryGetValue("--json", out string? output)) throw new ArgumentException("--json is required.");
        bool requireExecutable = options.TryGetValue("--require-executable", out string? required) && (bool.TryParse(required, out bool parsed) ? parsed : throw new ArgumentException("--require-executable must be true or false."));
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(catalog!));
        string root = Path.GetFullPath(options.GetValueOrDefault("--model-root") ?? document.RootElement.GetProperty("root").GetString()!);
        JsonElement models = document.RootElement.GetProperty("models");
        if (models.GetArrayLength() > 128) throw new ArgumentException("Catalog has more than 128 components.");
        if (worker)
        {
            string id = options.GetValueOrDefault("--id") ?? throw new ArgumentException("Worker ID required.");
            JsonElement model = models.EnumerateArray().Single(m => m.GetProperty("id").GetString() == id);
            CatalogResult result = Probe(model, root);
            File.WriteAllText(output, JsonSerializer.Serialize(result, CatalogJsonContext.Default.CatalogResult));
            return result.AssetStatus == "verified" ? 0 : 1;
        }
        List<CatalogResult> results = [];
        HashSet<string> ids = [];
        foreach (JsonElement model in models.EnumerateArray())
        {
            string id = model.GetProperty("id").GetString()!;
            if (!ids.Add(id)) throw new ArgumentException("Duplicate catalog model ID.");
            string temporary = Path.Combine(Path.GetTempPath(), $"maomi-catalog-{Guid.NewGuid():N}.json");
            ProcessStartInfo start = new(Environment.ProcessPath!) { UseShellExecute = false, RedirectStandardOutput = true, RedirectStandardError = true, CreateNoWindow = true };
            if (Path.GetFileNameWithoutExtension(Environment.ProcessPath!).Equals("dotnet", StringComparison.OrdinalIgnoreCase))
                start.ArgumentList.Add(Path.Combine(AppContext.BaseDirectory, "Maomi.LLM.Benchmarks.dll"));
            foreach (string arg in new[] { "--catalog-worker", Path.GetFullPath(catalog!), "--model-root", root, "--id", id, "--json", temporary }) start.ArgumentList.Add(arg);
            long tick = Stopwatch.GetTimestamp();
            try
            {
                using Process process = Process.Start(start) ?? throw new IOException("Unable to start catalog worker.");
                Task<string> stdout = process.StandardOutput.ReadToEndAsync(), stderr = process.StandardError.ReadToEndAsync();
                if (!process.WaitForExit(300_000)) { process.Kill(entireProcessTree: true); process.WaitForExit(); throw new IOException($"Catalog worker timed out: {id}"); }
                Task.WhenAll(stdout, stderr).GetAwaiter().GetResult();
                if (!File.Exists(temporary)) throw new IOException($"Catalog worker {id} failed ({process.ExitCode}): {stderr.Result}");
                CatalogResult result = JsonSerializer.Deserialize(File.ReadAllText(temporary), CatalogJsonContext.Default.CatalogResult)!;
                result = result with { FreshProcessWallMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds };
                results.Add(result);
                Console.WriteLine($"{id}: assets={result.AssetStatus}; compute={result.Compute}; {result.WeightFileBytes:N0} weight-file bytes");
            }
            finally { if (File.Exists(temporary)) File.Delete(temporary); }
        }
        int executable = results.Count(r => r.Compute == "Supported"), verified = results.Count(r => r.AssetStatus == "verified");
        CatalogReport report = new(DateTime.UtcNow.ToString("O"), RuntimeInformation.FrameworkDescription, RuntimeInformation.OSDescription,
            RuntimeInformation.ProcessArchitecture.ToString(), Environment.ProcessorCount,
            "Maomi CPU/BCL only. One fresh worker per component. Hash verification precedes inspect and warms OS file cache. FreshProcessWallMs includes verification/startup/exit, not model load. Unsupported load/inference/quality metrics are null. Working set includes CLR and hashing/probing overhead, not model inference RAM. PP-OCR det+rec are one system. Weight bytes are disk footprint, never a capacity recommendation. Default exit 0 means asset scan complete, not executable support; --require-executable true returns 3 for unsupported models.",
            results.Select(r => r.Group).Distinct().Count(), verified, executable, executable == results.Count, results.ToArray());
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(output))!);
        File.WriteAllText(output, JsonSerializer.Serialize(report, CatalogJsonContext.Default.CatalogReport));
        return verified != results.Count ? 1 : requireExecutable && executable != results.Count ? 3 : 0;
    }

    private static string ChildPath(string root, string relative)
    {
        if (Path.IsPathRooted(relative)) throw new ArgumentException("Catalog paths must be relative.");
        string path = Path.GetFullPath(Path.Combine(root, relative));
        if (!path.StartsWith(Path.TrimEndingDirectorySeparator(root) + Path.DirectorySeparatorChar, StringComparison.OrdinalIgnoreCase)) throw new ArgumentException("Catalog path escapes root.");
        return path;
    }

    private static CatalogResult Probe(JsonElement model, string root)
    {
        string id = model.GetProperty("id").GetString()!, task = model.GetProperty("task").GetString()!, format = model.GetProperty("format").GetString()!;
        string folder = ChildPath(root, id), group = model.TryGetProperty("group", out JsonElement g) ? g.GetString()! : id;
        List<string> issues = [], weights = []; long disk = 0, weightBytes = 0;
        long verifiedStart = Stopwatch.GetTimestamp();
        foreach (JsonElement asset in model.GetProperty("files").EnumerateArray())
        {
            string relative = asset.GetProperty("file").GetString()!, path = ChildPath(folder, relative);
            if (!File.Exists(path)) { issues.Add($"Missing: {relative}"); continue; }
            long length = new FileInfo(path).Length; disk = checked(disk + length);
            if (length != asset.GetProperty("bytes").GetInt64()) { issues.Add($"Size mismatch: {relative}"); continue; }
            using (FileStream stream = File.OpenRead(path))
            {
                if (asset.TryGetProperty("sha256", out JsonElement hash) && hash.ValueKind == JsonValueKind.String)
                {
                    string actual = Convert.ToHexStringLower(SHA256.HashData(stream));
                    if (!actual.Equals(hash.GetString(), StringComparison.OrdinalIgnoreCase)) issues.Add($"SHA-256 mismatch: {relative}");
                }
                else if (asset.TryGetProperty("gitBlobSha1", out JsonElement blob) && blob.ValueKind == JsonValueKind.String)
                {
                    using IncrementalHash git = IncrementalHash.CreateHash(HashAlgorithmName.SHA1);
                    git.AppendData(System.Text.Encoding.UTF8.GetBytes($"blob {length}\0"));
                    byte[] buffer = new byte[65536]; int count;
                    while ((count = stream.Read(buffer)) > 0) git.AppendData(buffer.AsSpan(0, count));
                    if (!Convert.ToHexStringLower(git.GetHashAndReset()).Equals(blob.GetString(), StringComparison.OrdinalIgnoreCase)) issues.Add($"Git blob hash mismatch: {relative}");
                }
                else issues.Add($"No trusted integrity hash: {relative}");
            }
            if (relative.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase) || relative.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase) || relative.EndsWith(".pdiparams", StringComparison.OrdinalIgnoreCase) || relative.EndsWith(".bin", StringComparison.OrdinalIgnoreCase))
            { weights.Add(path); weightBytes = checked(weightBytes + length); }
        }
        double verifyMs = Stopwatch.GetElapsedTime(verifiedStart).TotalMilliseconds;
        bool valid = issues.Count == 0 && weights.Count > 0;
        if (weights.Count == 0) issues.Add("No complete weight file available.");
        string capability = "NotEvaluated", container = "NotEvaluated", architecture = "NotEvaluated";
        double? inspect = null, load = null, first = null, warmP50 = null, warmP95 = null;
        long? controlled = null; List<CatalogIssue> nativeIssues = [];
        if (valid && format == "gguf")
        {
            ModelLoader loader = ModuleComposition.CreateLoader(task == "translation" ? new() { MaxControlledBytes = 1024L * 1024 * 1024 } : null); long tick = Stopwatch.GetTimestamp();
            string gguf = weights.First(p => p.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase));
            ModelDescriptor descriptor = loader.Inspect(gguf);
            inspect = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
            container = descriptor.Capability.Format.ToString(); architecture = descriptor.Architecture ?? "unknown";
            capability = descriptor.Capability.Compute.ToString();
            nativeIssues.AddRange(descriptor.Capability.Issues.Select(i => new CatalogIssue(i.Code.ToString(), i.ObjectName, i.Message)));
            if (descriptor.Capability.Compute == SupportStatus.Supported)
            {
                tick = Stopwatch.GetTimestamp(); using LoadedModel loaded = loader.Load(gguf);
                load = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                if (architecture == "maomimarian")
                {
                    using var translation = loaded.CreateMarianTranslationSession();
                    tick = Stopwatch.GetTimestamp(); _ = translation.Run("Hello, world!"); first = Stopwatch.GetElapsedTime(tick).TotalMicroseconds;
                    _ = translation.Run("Hello, world!");
                    double[] times = new double[5];
                    for (int i = 0; i < times.Length; i++) { tick = Stopwatch.GetTimestamp(); _ = translation.Run("Hello, world!"); times[i] = Stopwatch.GetElapsedTime(tick).TotalMicroseconds; }
                    Array.Sort(times); warmP50 = times[2]; warmP95 = times[4]; controlled = loader.Budget.HighWaterBytes;
                }
                else
                {
                using var session = loaded.CreateJevSession(); sbyte[] features = new sbyte[16];
                tick = Stopwatch.GetTimestamp(); _ = session.Run(features, "bench.txt"); first = Stopwatch.GetElapsedTime(tick).TotalMicroseconds;
                for (int i = 0; i < 32; i++) _ = session.Run(features, "bench.txt");
                double[] timings = new double[1024];
                for (int i = 0; i < timings.Length; i++) { tick = Stopwatch.GetTimestamp(); _ = session.Run(features, "bench.txt"); timings[i] = Stopwatch.GetElapsedTime(tick).TotalMicroseconds; }
                Array.Sort(timings); warmP50 = timings[511]; warmP95 = timings[972]; controlled = loader.Budget.HighWaterBytes;
                }
            }
            loader.CpuScheduler.Dispose();
        }
        else if (valid)
        {
            capability = "Unsupported"; container = "Unsupported";
            nativeIssues.Add(new("UnsupportedContainer", format, "Maomi currently accepts GGUF; this source checkpoint needs offline export and a model-specific pure C# adapter."));
        }
        using Process current = Process.GetCurrentProcess(); current.Refresh();
        return new(id, group, task, model.GetProperty("repo").GetString()!, model.GetProperty("revision").GetString()!, format,
            valid ? "verified" : "incomplete-or-invalid", disk, weightBytes, verifyMs, null, container, architecture, capability, inspect, load, first,
            warmP50, warmP95, controlled, current.TotalProcessorTime.TotalSeconds, current.WorkingSet64, current.PeakWorkingSet64, current.PrivateMemorySize64,
            null, issues.ToArray(), nativeIssues.ToArray());
    }
}

internal sealed record CatalogIssue(string Code, string Object, string Message);
internal sealed record CatalogResult(string Id, string Group, string Task, string Repo, string Revision, string SourceFormat,
    string AssetStatus, long TotalFileBytes, long WeightFileBytes, double VerificationMs, double? FreshProcessWallMs,
    string ContainerStatus, string Architecture, string Compute, double? InspectMs, double? LoadMs, double? FirstInferenceUs,
    double? WarmP50Us, double? WarmP95Us, long? ControlledHighWaterBytes, double ProcessCpuSeconds,
    long WorkingSetBytes, long PeakWorkingSetBytes, long PrivateBytes, double? QualityScore, string[] AssetIssues, CatalogIssue[] CapabilityIssues);
internal sealed record CatalogReport(string TimestampUtc, string Runtime, string Os, string Architecture, int LogicalProcessors,
    string MeasurementScope, int SystemCount, int VerifiedComponentCount, int ExecutableComponentCount, bool AllModelsExecutable, CatalogResult[] Results);

[JsonSerializable(typeof(CatalogReport))]
[JsonSerializable(typeof(CatalogResult))]
[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
internal partial class CatalogJsonContext : JsonSerializerContext;
