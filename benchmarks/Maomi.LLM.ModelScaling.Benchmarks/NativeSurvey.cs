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
    internal const string Header = "profile,format,weight_bytes,lanes,peak_workers,load_ms,first_ms,peak_controlled,requests,wall_ms,cpu_ms,managed_bytes,working_set_bytes,peak_working_set_bytes,private_bytes,tokens,generated,output_sha256,latencies_ms";

    // Measure independent requests sharing one loaded model, including any
    // internal projection parallelism allowed by the shared CPU budget.
    internal static void Measure<TSession, TResult>(string name, string file, ModelAdapter adapter,
        Func<LoadedModel, TSession> open, Func<TSession, TResult> run, Func<TResult, string> inspect)
        where TSession : IDisposable
    {
        using var process = Process.GetCurrentProcess();
        var weight = new FileInfo(file);
        string? reference = null;
        foreach (int lanes in new[] { 1, 4 })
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
            long start = Stopwatch.GetTimestamp();
            using (var model = loader.Load(file))
            {
                double load = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                var sessions = new List<TSession>();
                try
                {
                    for (int i = 0; i < lanes; i++) sessions.Add(open(model));
                    long firstStart = Stopwatch.GetTimestamp();
                    var first = run(sessions[0]);
                    double firstMs = Stopwatch.GetElapsedTime(firstStart).TotalMilliseconds;
                    reference ??= inspect(first);
                    var (tokens, generated) = Describe(first!);
                    if (inspect(first) != reference) throw new InvalidDataException(name);
                    foreach (var session in sessions)
                        if (inspect(run(session)) != reference) throw new InvalidDataException(name);
                    int count = name == "jev-event" ? 4096 : weight.Length >= 800L << 20
                        ? lanes == 1 ? 8 : 16 : lanes == 1 ? 24 : 48;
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
                    var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(reference)));
                    Console.WriteLine($"{name},{weight.Extension[1..]},{weight.Length},{lanes},{cpu.HighWaterCompute},{load:F3},{firstMs:F4},{loader.Budget.HighWaterBytes},{count},{ms:F4},{cost:F4},{alloc},{process.WorkingSet64},{process.PeakWorkingSet64},{process.PrivateMemorySize64},{tokens},{generated},{hash},{string.Join(' ', times.Select(v => v.ToString("F4")))}");
                }
                finally { foreach (var session in sessions) session.Dispose(); }
            }
            if (cpu.HighWaterCompute > lanes || cpu.ActiveCompute != 0 || cpu.QueuedOperations != 0 ||
                loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
                throw new InvalidOperationException(name + " CPU or resource leak");
        }
    }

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
        Maomi.LLM.Runtime.Models.Jev.JevOS.V5.JevOsResult r => (r.PromptTokens, 0),
        JevResult => (0, 0),
        _ => throw new InvalidDataException("Unexpected or truncated output")
    };
}
