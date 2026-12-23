using System.Diagnostics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;
using Maomi.LLM.Runtime.Onnx;
using V4 = Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsRuntime;
using Q4 = Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsRuntime;

if (args.Length != 5) throw new ArgumentException("Expected kind id path shape lanes.");
string kind = args[0], id = args[1], path = Path.GetFullPath(args[2]), shapeText = args[3];
int lanes = int.Parse(args[4]);
if (lanes is not (1 or 4)) throw new ArgumentOutOfRangeException(nameof(lanes));
using Process process = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows()) process.ProcessorAffinity = lanes == 1 ? 256 : 0x550;

if (kind == "onnx") RunOnnx();
else if (kind == "jevembed") RunJevEmbed();
else if (kind == "jevos") RunJevOs();
else throw new ArgumentException("Unknown kind.");

void RunOnnx()
{
    int[] shape = shapeText.Split('x', StringSplitOptions.RemoveEmptyEntries).Select(int.Parse).ToArray();
    process.Refresh();
    LoadMetrics load = CaptureLoadStart();
    var loader = new ModelLoader(new() { MaxControlledBytes = 4L << 30, MaxSessions = lanes, MaxCpuConcurrency = lanes });
    using var scheduler = loader.CpuScheduler;
    using var model = loader.LoadOnnx(path, shape);
    load = CaptureModelLoaded(load);
    var sessions = Enumerable.Range(0, lanes).Select(_ => model.CreateSession()).ToArray();
    try
    {
        var input = new float[model.Input.Elements];
        Func<int, float[]> run = lane =>
        {
            var output = new float[model.Output.Elements];
            sessions[lane].Run(input, output);
            return output;
        };
        Measure(run, result => new { sum = result.Sum(static value => (double)value), n = result.Length,
            head = string.Join(',', result.Take(4)) }, load, loader, 16, 32);
    }
    finally { foreach (var session in sessions) session.Dispose(); }
}

void RunJevEmbed()
{
    MeasureHandle<JevEmbedSession, Maomi.LLM.Runtime.Models.Embedding.EmbeddingResult>(load: () =>
    {
        var loader = new ModelLoader(new() { MaxControlledBytes = 4L << 30, MaxSessions = lanes, MaxCpuConcurrency = lanes },
            adapters: new(JevEmbedRuntime.Qwen2Adapter, JevEmbedRuntime.Qwen3Adapter));
        return (loader, loader.Load(path));
    }, open: model => model.CreateJevEmbedSession(), run: session => session.Run("The train from London arrives at noon."),
        inspect: result => new { result.TokenCount, result.Truncated, sum = result.Vector.Sum(static value => (double)value) });
}

void RunJevOs()
{
    if (id is "jevos-v4-q4_k_m" or "jevos-v4-q4")
    {
        MeasureHandle<Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsSession,
            Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsResult>(load: () =>
        {
            var loader = new ModelLoader(Q4.CreateEngineOptions() with { MaxCpuConcurrency = lanes }, adapters: new(Q4.Adapter));
            return (loader, loader.Load(path));
        }, open: model => Q4.CreateJevOsSession(model),
            run: session => session.Run("The train from London arrives at noon.", "Does the train arrive at noon?"),
            inspect: result => new { result.NoLogit, result.YesLogit, result.YesProbability, result.PromptTokens });
        return;
    }
    MeasureHandle<Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsSession,
        Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsResult>(load: () =>
    {
        var loader = new ModelLoader(V4.CreateEngineOptions() with { MaxCpuConcurrency = lanes }, adapters: new(V4.Adapter));
        return (loader, loader.Load(path));
    }, open: model => V4.CreateJevOsSession(model),
        run: session => session.Run("The train from London arrives at noon.", "Does the train arrive at noon?"),
        inspect: result => new { result.NoLogit, result.YesLogit, result.YesProbability, result.PromptTokens });
}

void MeasureHandle<TSession, TResult>(Func<(ModelLoader Loader, LoadedModel Model)> load,
    Func<LoadedModel, TSession> open, Func<TSession, TResult> run, Func<TResult, object> inspect) where TSession : IDisposable
{
    process.Refresh();
    LoadMetrics started = CaptureLoadStart();
    var pair = load();
    started = CaptureModelLoaded(started);
    using var scheduler = pair.Loader.CpuScheduler;
    using var model = pair.Model;
    var sessions = Enumerable.Range(0, lanes).Select(_ => open(model)).ToArray();
    try { Measure(lane => run(sessions[lane]), inspect, started, pair.Loader, 8, 16); }
    finally { foreach (var session in sessions) session.Dispose(); }
}

void Measure<TResult>(Func<int, TResult> run, Func<TResult, object> inspect, LoadMetrics load, ModelLoader loader,
    int oneCount, int fourCount)
{
    process.Refresh();
    double modelLoadMs = load.ModelLoadMs;
    double sessionInitMs = ElapsedMilliseconds(load.SessionInitTimestamp);
    double loadMs = modelLoadMs + sessionInitMs;
    double loadCpuMs = (process.TotalProcessorTime - load.Cpu).TotalMilliseconds;
    long loadManagedBytes = GC.GetTotalAllocatedBytes(true) - load.ManagedBytes;
    long workingSetAfterLoad = process.WorkingSet64;
    long privateAfterLoad = process.PrivateMemorySize64;
    long managedHeapPeakBytes = ObserveManagedHeapPeak(load.ManagedHeapPeakBytes);
    TimeSpan firstCpuStart = process.TotalProcessorTime;
    long firstManagedStart = GC.GetTotalAllocatedBytes(true);
    long firstStart = Stopwatch.GetTimestamp();
    TResult first = run(0);
    double firstMs = ElapsedMilliseconds(firstStart);
    process.Refresh();
    double firstCpuMs = (process.TotalProcessorTime - firstCpuStart).TotalMilliseconds;
    long firstManagedBytes = GC.GetTotalAllocatedBytes(true) - firstManagedStart;
    long workingSetAfterFirst = process.WorkingSet64;
    long privateAfterFirst = process.PrivateMemorySize64;
    managedHeapPeakBytes = ObserveManagedHeapPeak(managedHeapPeakBytes);
    string expected = JsonSerializer.Serialize(inspect(first));
    for (int lane = 0; lane < lanes; lane++)
    {
        TResult warmup = run(lane);
        managedHeapPeakBytes = ObserveManagedHeapPeak(managedHeapPeakBytes);
        if (JsonSerializer.Serialize(inspect(warmup)) != expected) throw new InvalidDataException("Warmup mismatch.");
    }
    int roundsPerLane = Math.Max(oneCount, fourCount / 4);
    if (int.TryParse(Environment.GetEnvironmentVariable("MAOMI_EXTRA_MIN_LANE_ROUNDS"), out int configuredRounds))
        roundsPerLane = Math.Max(roundsPerLane, configuredRounds);
    int count = Math.Max(100 * lanes, roundsPerLane * lanes);
    var times = new double[count];
    var results = new TResult[count];
    var ready = new CountdownEvent(lanes);
    var go = new ManualResetEventSlim();
    var failures = new Exception?[lanes];
    var threads = Enumerable.Range(0, lanes).Select(lane => new Thread(() =>
    {
        try
        {
            ready.Signal();
            go.Wait();
            for (int index = lane; index < count; index += lanes)
            {
                long tick = Stopwatch.GetTimestamp();
                results[index] = run(lane);
                times[index] = ElapsedMilliseconds(tick);
            }
        }
        catch (Exception error) { failures[lane] = error; }
    })).ToArray();
    foreach (var thread in threads) thread.Start();
    ready.Wait();
    GC.Collect();
    GC.WaitForPendingFinalizers();
    GC.Collect();
    process.Refresh();
    TimeSpan cpuStart = process.TotalProcessorTime;
    long allocStart = GC.GetTotalAllocatedBytes(true);
    long start = Stopwatch.GetTimestamp();
    go.Set();
    foreach (var thread in threads) thread.Join();
    double wallMs = ElapsedMilliseconds(start);
    process.Refresh();
    long allocated = GC.GetTotalAllocatedBytes(true) - allocStart;
    double cpuMs = (process.TotalProcessorTime - cpuStart).TotalMilliseconds;
    managedHeapPeakBytes = ObserveManagedHeapPeak(managedHeapPeakBytes);
    foreach (var failure in failures)
        if (failure != null) throw new InvalidOperationException("Measured worker failed.", failure);
    foreach (var result in results)
        if (JsonSerializer.Serialize(inspect(result)) != expected) throw new InvalidDataException("Measured output mismatch.");
    Array.Sort(times);
    double p50 = (times[(times.Length - 1) / 2] + times[times.Length / 2]) / 2;
    double p95 = times[(int)Math.Ceiling(times.Length * .95) - 1];
    double p99 = times[(int)Math.Ceiling(times.Length * .99) - 1];
    if (loader.CpuScheduler.ActiveCompute != 0 || loader.CpuScheduler.QueuedOperations != 0)
        throw new InvalidOperationException("CPU scheduler did not drain.");
    var report = new
    {
        kind, id, path, lanes, logical = Environment.ProcessorCount,
        format = new FileInfo(path).Extension.TrimStart('.'), weightBytes = new FileInfo(path).Length,
        loadMs, modelLoadMs, sessionInitMs, firstMs, loadCpuMs, loadManagedBytes, firstCpuMs, firstManagedBytes,
        workingSetBeforeLoad = load.WorkingSet, workingSetAfterLoad, workingSetAfterFirst,
        privateBeforeLoad = load.PrivateBytes, privateAfterLoad, privateAfterFirst,
        count, p50Ms = p50, p95Ms = p95, p99Ms = p99, meanMs = times.Average(), minMs = times[0], maxMs = times[^1],
        wallMs, requestsPerSecond = count * 1000 / wallMs, cpuMs, allocatedBytes = allocated,
        controlledPeakBytes = loader.Budget.HighWaterBytes, managedHeapPeakBytes, workingSetBytes = process.WorkingSet64,
        peakWorkingSetBytes = process.PeakWorkingSet64, privateBytes = process.PrivateMemorySize64,
        backend = "cpu", gpuPeakMiB = (double?)null, gpuProbeStatus = "set-by-runner",
        avx2 = Avx2.IsSupported, affinity = OperatingSystem.IsWindows() ? (long)process.ProcessorAffinity : 0,
        output = JsonSerializer.Deserialize<JsonElement>(expected), times
    };
    Console.WriteLine(JsonSerializer.Serialize(report));
}

LoadMetrics CaptureLoadStart()
{
    process.Refresh();
    long managedHeapPeakBytes = GC.GetTotalMemory(false);
    return new(process.TotalProcessorTime, GC.GetTotalAllocatedBytes(true), process.WorkingSet64,
        process.PrivateMemorySize64, Stopwatch.GetTimestamp(), 0, 0, managedHeapPeakBytes);
}

LoadMetrics CaptureModelLoaded(LoadMetrics load)
{
    long modelLoadedTimestamp = Stopwatch.GetTimestamp();
    double modelLoadMs = Stopwatch.GetElapsedTime(load.Timestamp, modelLoadedTimestamp).TotalMilliseconds;
    long managedHeapPeakBytes = ObserveManagedHeapPeak(load.ManagedHeapPeakBytes);
    return load with
    {
        ModelLoadMs = modelLoadMs,
        SessionInitTimestamp = modelLoadedTimestamp,
        ManagedHeapPeakBytes = managedHeapPeakBytes
    };
}

static long ObserveManagedHeapPeak(long currentPeak) => Math.Max(currentPeak, GC.GetTotalMemory(false));

static double ElapsedMilliseconds(long start) => Stopwatch.GetElapsedTime(start).TotalMilliseconds;

readonly record struct LoadMetrics(TimeSpan Cpu, long ManagedBytes, long WorkingSet, long PrivateBytes,
    long Timestamp, double ModelLoadMs, long SessionInitTimestamp, long ManagedHeapPeakBytes);
