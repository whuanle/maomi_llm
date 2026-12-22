using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using Maomi.LLM.Runtime.Models.Translation.Marian;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

internal static class NativeSurvey
{
    internal const string Header = "profile,format,weight_bytes,lanes,logical,peak_workers,load_ms,model_load_ms,session_init_ms,first_ms,peak_controlled,requests,wall_ms,cpu_ms,managed_bytes,working_set_bytes,peak_working_set_bytes,private_bytes,tokens,generated,output_sha256,latencies_ms,load_cpu_ms,load_managed_bytes,working_set_before_load_bytes,working_set_after_load_bytes,working_set_after_first_bytes,private_before_load_bytes,private_after_load_bytes,private_after_first_bytes,first_cpu_ms,first_managed_bytes,backend,modelPath,modelBytes,modelSha256,managedHeapPeakBytes";

    // Measure independent requests sharing one loaded model, including any
    // internal projection parallelism allowed by the shared CPU budget.
    internal static void Measure<TSession, TResult>(string name, string file, ModelAdapter adapter,
        Func<LoadedModel, TSession> open, Func<TSession, TResult> run, Func<TResult, string> inspect)
        where TSession : IDisposable
    {
        using var process = Process.GetCurrentProcess();
        string modelPath = Path.GetFullPath(file);
        var weight = new FileInfo(modelPath);
        long modelBytes = weight.Length;
        string? reference = null;
        var rows = new List<(string Values, long ManagedHeapPeakBytes)>();
        int[] selectedLanes = Environment.GetEnvironmentVariable("MAOMI_SURVEY_LANES") is string selected
            ? [int.TryParse(selected, out int parsed) && parsed is 1 or 4
                ? parsed
                : throw new ArgumentException("Expected MAOMI_SURVEY_LANES to be 1 or 4.")]
            : [1, 4];
        foreach (int lanes in selectedLanes)
        {
            if (OperatingSystem.IsWindows())
                process.ProcessorAffinity = lanes == 1 ? 256 : 0x550;
            EngineOptions options = adapter == WattFlashRuntime.Adapter ? WattFlashRuntime.CreateEngineOptions() : new();
            var loader = new ModelLoader(options with
            {
                MaxControlledBytes = 8L << 30, MaxSessions = lanes, MaxCpuConcurrency = lanes,
                GgufReadLimits = new() { MaxMetadataBytes = 128L << 20 }
            }, adapters: new ModelAdapterRegistry(adapter));
            using var cpu = loader.CpuScheduler;
            process.Refresh();
            long workingSetBeforeLoad = process.WorkingSet64;
            long privateBeforeLoad = process.PrivateMemorySize64;
            TimeSpan loadCpuStart = process.TotalProcessorTime;
            long loadAllocationStart = GC.GetTotalAllocatedBytes(true);
            long managedHeapBeforeLoad = GC.GetTotalMemory(false);
            long start = Stopwatch.GetTimestamp();
            using (var model = loader.Load(modelPath))
            {
                long modelLoadedAt = Stopwatch.GetTimestamp();
                double modelLoadMs = Stopwatch.GetElapsedTime(start, modelLoadedAt).TotalMilliseconds;
                var sessions = new List<TSession>();
                try
                {
                    for (int i = 0; i < lanes; i++) sessions.Add(open(model));
                    long sessionsReadyAt = Stopwatch.GetTimestamp();
                    double sessionInitMs = Stopwatch.GetElapsedTime(modelLoadedAt, sessionsReadyAt).TotalMilliseconds;
                    double load = modelLoadMs + sessionInitMs;
                    process.Refresh();
                    double loadCpuMs = (process.TotalProcessorTime - loadCpuStart).TotalMilliseconds;
                    long loadManagedBytes = GC.GetTotalAllocatedBytes(true) - loadAllocationStart;
                    long managedHeapAfterLoad = GC.GetTotalMemory(false);
                    long workingSetAfterLoad = process.WorkingSet64;
                    long privateAfterLoad = process.PrivateMemorySize64;
                    long managedHeapBeforeFirst = GC.GetTotalMemory(false);
                    TimeSpan firstCpuStart = process.TotalProcessorTime;
                    long firstAllocationStart = GC.GetTotalAllocatedBytes(true);
                    long firstStart = Stopwatch.GetTimestamp();
                    var first = run(sessions[0]);
                    double firstMs = Stopwatch.GetElapsedTime(firstStart).TotalMilliseconds;
                    process.Refresh();
                    double firstCpuMs = (process.TotalProcessorTime - firstCpuStart).TotalMilliseconds;
                    long firstManagedBytes = GC.GetTotalAllocatedBytes(true) - firstAllocationStart;
                    long managedHeapAfterFirst = GC.GetTotalMemory(false);
                    long workingSetAfterFirst = process.WorkingSet64;
                    long privateAfterFirst = process.PrivateMemorySize64;
                    reference ??= inspect(first);
                    var (tokens, generated) = Describe(first!);
                    if (inspect(first) != reference) throw new InvalidDataException(name);
                    foreach (var session in sessions)
                        if (inspect(run(session)) != reference) throw new InvalidDataException(name);
                    int minimumRounds = Math.Max(100,
                        int.TryParse(Environment.GetEnvironmentVariable("MAOMI_SURVEY_MIN_LANE_ROUNDS"), out int configuredRounds)
                            ? configuredRounds
                            : 0);
                    int roundsPerLane = name == "jev-event" ? 4096 : minimumRounds;
                    int count = roundsPerLane * lanes;
                    if (Environment.GetEnvironmentVariable("MAOMI_SURVEY_LONG") == "1")
                        count = lanes == 1 ? 4 : 8;
                    if (lanes == 4 && Environment.GetEnvironmentVariable("MAOMI_SURVEY_FOUR_LANE_ROUNDS") is string rounds)
                    {
                        if (!int.TryParse(rounds, out int perLane) || perLane is < 1 or > 4096)
                            throw new ArgumentException("Expected 1..4096 requests per lane.");
                        count = perLane * lanes;
                    }
                    var times = new double[count];
                    var results = new TResult[count];
                    using var ready = new CountdownEvent(lanes);
                    using var go = new ManualResetEventSlim();
                    bool warmAll = Environment.GetEnvironmentVariable("MAOMI_SURVEY_WARM_ALL") == "1";
                    using var startWarmup = new Barrier(lanes);
                    var failures = new Exception?[lanes];
                    var threads = Enumerable.Range(0, lanes).Select(i => new Thread(() =>
                    {
                        try
                        {
                            if (warmAll)
                            {
                                startWarmup.SignalAndWait();
                                if (inspect(run(sessions[i])) != reference) throw new InvalidDataException(name);
                            }
                        }
                        catch (Exception error) { failures[i] = error; }
                        finally { ready.Signal(); }
                        go.Wait();
                        if (failures[i] != null) return;
                        try
                        {
                            for (int j = i; j < count; j += lanes)
                            {
                                long t = Stopwatch.GetTimestamp();
                                results[j] = run(sessions[i]);
                                times[j] = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
                            }
                        }
                        catch (Exception error) { failures[i] = error; }
                    })).ToArray();
                    foreach (var thread in threads) thread.Start();
                    ready.Wait();
                    GC.Collect();
                    GC.WaitForPendingFinalizers();
                    GC.Collect();
                    process.Refresh();
                    var cpuStart = process.TotalProcessorTime;
                    long alloc = GC.GetTotalAllocatedBytes(true);
                    start = Stopwatch.GetTimestamp();
                    go.Set();
                    foreach (var thread in threads) thread.Join();
                    double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    alloc = GC.GetTotalAllocatedBytes(true) - alloc;
                    process.Refresh();
                    double cost = (process.TotalProcessorTime - cpuStart).TotalMilliseconds;
                    foreach (var error in failures)
                        if (error != null) throw new InvalidOperationException(name, error);
                    foreach (var result in results)
                        if (inspect(result) != reference) throw new InvalidDataException(name + " changed output");
                    long managedHeapAtEnd = GC.GetTotalMemory(false);
                    long managedHeapPeakBytes = Math.Max(
                        Math.Max(managedHeapBeforeLoad, managedHeapAfterLoad),
                        Math.Max(Math.Max(managedHeapBeforeFirst, managedHeapAfterFirst), managedHeapAtEnd));
                    var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(reference)));
                    rows.Add(($"{name},{weight.Extension[1..]},{modelBytes},{lanes},{Environment.ProcessorCount},{cpu.HighWaterCompute},{load:F6},{modelLoadMs:F6},{sessionInitMs:F6},{firstMs:F4},{loader.Budget.HighWaterBytes},{count},{ms:F4},{cost:F4},{alloc},{process.WorkingSet64},{process.PeakWorkingSet64},{process.PrivateMemorySize64},{tokens},{generated},{hash},{string.Join(' ', times.Select(v => v.ToString("F4")))},{loadCpuMs:F4},{loadManagedBytes},{workingSetBeforeLoad},{workingSetAfterLoad},{workingSetAfterFirst},{privateBeforeLoad},{privateAfterLoad},{privateAfterFirst},{firstCpuMs:F4},{firstManagedBytes},cpu", managedHeapPeakBytes));
                }
                finally { foreach (var session in sessions) session.Dispose(); }
            }
            if (cpu.HighWaterCompute > lanes || cpu.ActiveCompute != 0 || cpu.QueuedOperations != 0 ||
                loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
                throw new InvalidOperationException(name + " CPU or resource leak");
        }
        string modelSha256 = HashFile(modelPath);
        string csvModelPath = CsvField(modelPath);
        foreach (var row in rows)
            Console.WriteLine($"{row.Values},{csvModelPath},{modelBytes},{modelSha256},{row.ManagedHeapPeakBytes}");
    }

    private static string HashFile(string path)
    {
        using var input = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(input));
    }

    private static string CsvField(string value) =>
        value.Contains(',') || value.Contains('"') || value.Contains('\r') || value.Contains('\n')
            ? $"\"{value.Replace("\"", "\"\"")}\""
            : value;

    private static (int Input, int Generated) Describe(object result) => result switch
    {
        EmbeddingResult { Truncated: false } r => (r.TokenCount, 0),
        HunyuanTranslationResult { ForcedEos: false } r => (r.InputTokenCount, r.GeneratedTokenCount),
        PlamoTranslationResult { ForcedEos: false } r => (r.InputTokenCount, r.GeneratedTokenCount),
        IndexTranslateTranslationResult { ForcedEos: false } r => (r.InputTokenCount, r.GeneratedTokenCount),
        MarianTranslationResult { ForcedEos: false } r => (r.InputTokenCount, r.GeneratedTokenCount),
        M2M100TranslationResult { ForcedEos: false } r => (r.SourceTokenCount, r.GeneratedTokenCount),
        DecisionResult r => (r.ComputedTokens, 0),
        Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsResult r => (r.PromptTokens, 0),
        Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsResult r => (r.PromptTokens, 0),
        Maomi.LLM.Runtime.Models.Jev.JevOS.V5.JevOsResult r => (r.PromptTokens, 0),
        JevResult => (0, 0),
        _ => throw new InvalidDataException("Unexpected or truncated output")
    };
}
