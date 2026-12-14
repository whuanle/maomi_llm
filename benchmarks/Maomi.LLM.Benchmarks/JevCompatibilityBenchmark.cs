using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Models.Jev;

namespace Maomi.LLM.Benchmarks;

// Deliberately register only JEV. An embedding/translation adapter must not turn
// a similarly named community model into a successful JEV compatibility result.
internal static class JevCompatibilityBenchmark
{
    internal static int Run(string[] args)
    {
        Dictionary<string, string> options = new(StringComparer.Ordinal);
        if (args.Length % 2 != 0) throw new ArgumentException("Each option needs one value.");
        for (int i = 0; i < args.Length; i += 2)
            if (args[i] is not ("--jev-compatibility" or "--json" or "--metadata-mb" or "--expect") ||
                string.IsNullOrWhiteSpace(args[i + 1]) || !options.TryAdd(args[i], args[i + 1]))
                throw new ArgumentException("Unknown, empty or duplicate JEV compatibility option.");
        string path = Path.GetFullPath(options.GetValueOrDefault("--jev-compatibility") ?? throw new ArgumentException("Model required."));
        string output = options.GetValueOrDefault("--json") ?? throw new ArgumentException("--json required.");
        string expected = options.GetValueOrDefault("--expect") ?? throw new ArgumentException("--expect supported|rejected required.");
        if (expected is not ("supported" or "rejected")) throw new ArgumentException("Invalid expectation.");
        if (!int.TryParse(options.GetValueOrDefault("--metadata-mb", "16"), out int metadataMb) || metadataMb is < 1 or > 512)
            throw new ArgumentException("--metadata-mb must be in 1..512.");

        // Opening/hashing errors are operational failures, never expected rejection.
        using FileStream file = File.OpenRead(path);
        long fileBytes = file.Length;
        string sha = Convert.ToHexStringLower(SHA256.HashData(file));
        file.Dispose();
        ModelLoader loader = new(new EngineOptions
        {
            MaxControlledBytes = 2L * 1024 * 1024 * 1024,
            GgufReadLimits = new() { MaxMetadataBytes = metadataMb * 1024L * 1024 }
        }, adapters: new ModelAdapterRegistry(JevRuntime.Adapter));
        using var scheduler = loader.CpuScheduler;
        using Process process = Process.GetCurrentProcess();
        long tick = Stopwatch.GetTimestamp();
        ModelDescriptor descriptor = loader.Inspect(path);
        double inspectMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
        long afterInspect = loader.Budget.ReservedBytes;
        double? loadMs = null, firstUs = null, p50 = null, p95 = null, p99 = null;
        long? allocated = null;
        string? errorCode = null, errorObject = null, errorMessage = null;
        bool loaded = false, behavior = false;
        long checksum = 0;
        long loadStarted = Stopwatch.GetTimestamp();
        try
        {
            using LoadedModel model = loader.Load(path);
            loadMs = Stopwatch.GetElapsedTime(loadStarted).TotalMilliseconds;
            loaded = true;
            using JevSession session = model.CreateJevSession();
            sbyte[] features = Enumerable.Range(0, 16).Select(i => (sbyte)(i - 8)).ToArray();
            tick = Stopwatch.GetTimestamp();
            JevResult first = session.Run(features, "兼容性/bench.txt");
            firstUs = Stopwatch.GetElapsedTime(tick).TotalMicroseconds;
            session.Reset();
            JevResult replay = session.Run(features, "兼容性/bench.txt"u8);
            if (!first.Logits.SequenceEqual(replay.Logits) || !first.Scores.SequenceEqual(replay.Scores) || !first.NextState.SequenceEqual(replay.NextState))
                throw new InvalidDataException("Reset/UTF-8 replay differs from first inference.");
            sbyte[] before = new sbyte[32], after = new sbyte[32];
            session.CopyState(before);
            using CancellationTokenSource cancelled = new(); cancelled.Cancel();
            try { session.Run(features, "cancel.txt", cancelled.Token); throw new InvalidDataException("Cancelled run succeeded."); }
            catch (OperationCanceledException e) when (e.CancellationToken == cancelled.Token) { }
            session.CopyState(after);
            if (!before.SequenceEqual(after)) throw new InvalidDataException("Cancelled run changed state.");
            using (JevSession independent = model.CreateJevSession())
                if (!first.Scores.SequenceEqual(independent.Run(features, "兼容性/bench.txt").Scores))
                    throw new InvalidDataException("New session is not independent.");
            behavior = true;
            for (int i = 0; i < 256; i++) _ = session.Run(features, "兼容性/bench.txt"u8);
            double[] times = new double[4096];
            long allocationStart = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < times.Length; i++)
            {
                tick = Stopwatch.GetTimestamp();
                JevResult result = session.Run(features, "兼容性/bench.txt"u8);
                times[i] = Stopwatch.GetElapsedTime(tick).TotalMicroseconds;
                checksum += result.Scores[0];
            }
            allocated = GC.GetAllocatedBytesForCurrentThread() - allocationStart;
            Array.Sort(times);
            p50 = times[(int)Math.Ceiling(times.Length * .50) - 1];
            p95 = times[(int)Math.Ceiling(times.Length * .95) - 1];
            p99 = times[(int)Math.Ceiling(times.Length * .99) - 1];
        }
        catch (EngineException error) when (!loaded)
        {
            errorCode = error.Code.ToString(); errorObject = error.ObjectName; errorMessage = error.Message;
        }
        double loadAttemptMs = loadMs ?? Stopwatch.GetElapsedTime(loadStarted).TotalMilliseconds;
        // Only a genuine schema/architecture/layout rejection qualifies. Truncated,
        // missing and budget-limited assets are never compatibility passes.
        bool rejected = !loaded && descriptor.Capability.Format == FormatStatus.Valid &&
            errorCode is "UnsupportedArchitecture" or "UnsupportedProfile" or "UnsupportedTensorType" or "InvalidModelSchema";
        bool released = afterInspect == 0 && loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 &&
            scheduler.ActiveCompute == 0 && scheduler.QueuedOperations == 0;
        bool passed = released && (expected == "supported" ? loaded && behavior : rejected);
        process.Refresh();
        JevCompatibilityReport report = new(DateTime.UtcNow.ToString("O"), RuntimeInformation.FrameworkDescription,
            RuntimeInformation.OSDescription, Environment.ProcessorCount, path, fileBytes, sha, metadataMb, expected, passed,
            descriptor.Architecture, descriptor.Profile, descriptor.Capability.Format.ToString(), descriptor.Capability.Compute.ToString(),
            descriptor.Tensors.Count, descriptor.WeightBytes, descriptor.Document?.AccountedMetadataBytes, loader.ParseReservationBytes,
            descriptor.Tensors.GroupBy(t => t.Type).Select(g => new JevTensorType(g.Key, g.Count())).ToArray(),
            descriptor.Capability.Issues.Select(i => new JevProbeIssue(i.Code.ToString(), i.ObjectName, i.Message)).ToArray(),
            inspectMs, loadAttemptMs, loaded, loadMs, firstUs, p50, p95, p99, allocated, checksum, behavior,
            errorCode, errorObject, errorMessage, afterInspect, loader.Budget.ReservedBytes, loader.Budget.ActiveSessions,
            scheduler.ActiveCompute, scheduler.QueuedOperations,
            loader.Budget.HighWaterBytes, process.WorkingSet64, process.PeakWorkingSet64,
            "Only Maomi.LLM.Runtime + JevRuntime.Adapter. Hashing precedes inspection and warms OS cache. Load attempt includes validation; failed load has null load/inference timings. 256 warmups + 4096 serial measured events; state carries between events. No throughput inference for rejected models. Process RSS includes CLR/metadata/hash overhead; controlled high water includes conservative parser admission. First inference is process cold, not disk cold.");
        File.WriteAllText(output, JsonSerializer.Serialize(report, JevCompatibilityJsonContext.Default.JevCompatibilityReport));
        Console.WriteLine($"JEV {Path.GetFileName(path)}: format={report.Format}, architecture={report.Architecture}, loaded={loaded}, expected={expected}, pass={passed}, error={errorCode}, released={released}");
        return passed ? 0 : 3;
    }
}

internal sealed record JevTensorType(uint Type, int Count);
internal sealed record JevProbeIssue(string Code, string Object, string Message);
internal sealed record JevCompatibilityReport(string TimestampUtc, string Runtime, string Os, int LogicalProcessors,
    string ModelPath, long FileBytes, string Sha256, int MetadataMb, string Expected, bool Passed,
    string? Architecture, string? Profile, string Format, string Compute, int TensorCount, ulong? WeightBytes,
    ulong? AccountedMetadataBytes, long ParseReservationBytes,
    JevTensorType[] TensorTypes, JevProbeIssue[] Issues, double InspectMs, double LoadAttemptMs,
    bool Loaded, double? LoadMs, double? FirstInferenceUs, double? WarmP50Us, double? WarmP95Us, double? WarmP99Us,
    long? MeasuredManagedAllocatedBytes, long Checksum, bool SessionChecksPassed, string? LoadErrorCode,
    string? LoadErrorObject, string? LoadErrorMessage, long ReservedAfterInspect, long ReservedAfterDispose,
    int ActiveSessionsAfterDispose, int ActiveComputeAfterDispose, int QueuedAfterDispose,
    long ControlledHighWaterBytes, long WorkingSetBytes, long PeakWorkingSetBytes, string Scope);

[JsonSerializable(typeof(JevCompatibilityReport))]
[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
internal partial class JevCompatibilityJsonContext : JsonSerializerContext;
