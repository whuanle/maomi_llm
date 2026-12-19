using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV3;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
using Maomi.LLM.Runtime.Onnx;
using S = Sdcb.SimdPaddleOCR;

if (args.Length != 10) throw new ArgumentException("engine lanes count repeat warm file v3-en|v3-zh|v4|v5|v6 modelDir dictionary dataDir");
const string simdRevision = "3.0.0+6c879aad45de8fcf870a65c9531d3bc7da72fb77";
string actualSimdRevision = typeof(S.PaddleOcrRecognizer).Assembly
    .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "";
if (actualSimdRevision != simdRevision) throw new InvalidOperationException($"Unexpected SimdPaddleOCR revision: {actualSimdRevision}.");
var version = args[6];
if (version is not ("v5" or "v6") && !(args[0] == "maomi" && version is "v3-en" or "v3-zh" or "v4"))
    throw new ArgumentException("Unknown profile");
var engine = args[0]; int lanes = int.Parse(args[1]), count = int.Parse(args[2]), repeat = int.Parse(args[3]), warm = int.Parse(args[4]);
string file = args[5], dir = args[7], dictionary = args[8], data = args[9];
if (lanes is not (1 or 4) || count < 1 || repeat < 1 || warm < 0) throw new ArgumentException("Invalid workload");
using var proc = Process.GetCurrentProcess();
if (!OperatingSystem.IsWindows()) throw new PlatformNotSupportedException();
proc.ProcessorAffinity = lanes == 1 ? 256 : 0x550;
var input = File.ReadAllLines(Path.Combine(data, "rows.tsv")).Take(count).Select(l => l.Split('\t')).Select(a =>
{
    var pixels = File.ReadAllBytes(Path.Combine(data, a[0] + ".rgb"));
    if (Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(pixels)) != a[4]) throw new InvalidDataException(a[0]);
    return new Row(a[0], int.Parse(a[1]), int.Parse(a[2]), pixels);
}).ToArray();
if (input.Length != count || count % lanes != 0) throw new ArgumentException("count");
var outputs = new Result[repeat * count];
bool fp32 = engine is ("maomi" or "onnx" or "aligned") && Environment.GetEnvironmentVariable("MAOMI_FP32") == "1";
bool dedicated = engine == "maomi" && Environment.GetEnvironmentVariable("MAOMI_DEDICATED") == "1";
bool borrowed = engine == "maomi" && Environment.GetEnvironmentVariable("MAOMI_BORROW") == "1";
bool pooledInputs = engine == "maomi" && !borrowed &&
    Environment.GetEnvironmentVariable("MAOMI_POOLED_INPUTS") != "0";
if (borrowed && (dedicated || Environment.GetEnvironmentVariable("OCR_DIAG") == "1"))
    throw new ArgumentException("Borrowed synchronous recognition does not support dedicated workers or diagnostics.");
long resident = 0;
Func<long?> controlledPeakBytes = static () => null;
proc.Refresh();
long workingSetBeforeLoad = proc.WorkingSet64;
long privateBeforeLoad = proc.PrivateMemorySize64;
TimeSpan loadCpuStart = proc.TotalProcessorTime;
long loadAllocationStart = GC.GetTotalAllocatedBytes(true);
long managedHeapPeakBytes = GC.GetTotalMemory(false);
long modelLoadedAt = 0;
var start = Stopwatch.GetTimestamp();
if (engine == "simd")
{
    using var stream = File.OpenRead(Path.Combine(dir, "original.onnx"));
    using var model = S.OnnxSharp.Model.Load(stream);
    MarkModelLoaded();
    using var rec = new S.PaddleOcrRecognizer(model, File.ReadAllBytes(dictionary), new S.PaddleOcrRecognizerOptions
    {
        Backend = S.OcrBackend.Cpu,
        AdaptiveWidth = false,
        TargetWidth = 320,
        MaxPooledSessions = lanes,
        Bidi = S.PaddleOcrBidiMode.None
    });
    if (rec.ClassCount != (version == "v5" ? 18385 : 6906)) throw new InvalidDataException();
    Test((i, p) =>
    {
        var r = rec.Recognize(p.Pixels, p.W, p.H, p.W * 3, S.ImagePixelFormat.Rgb24);
        if (r.TimeSteps != 40 || r.TensorWidth != 320) throw new InvalidOperationException("shape");
        return (r.Text, r.Score);
    });
}
else if (engine is "onnx" or "aligned")
{
    var loader = new ModelLoader(new() { MaxSessions = lanes, MaxCpuConcurrency = lanes,
        CpuKernels = new() { AllowFp32Accumulation = fp32 } });
    using var scheduler = loader.CpuScheduler;
    if (fp32 && !loader.Kernels.UsesFp32Fma) throw new PlatformNotSupportedException("AVX2/FMA required.");
    using (var model = loader.LoadOnnx(Path.Combine(dir, "original.onnx"), [1, 3, 48, 320]))
    {
        MarkModelLoaded();
        string[] labels = ["", .. File.ReadAllLines(dictionary), " "];
        if (model.Output.Shape is not [1, 40, var classes] || classes != labels.Length ||
            classes != (version == "v5" ? 18385 : 6906)) throw new InvalidDataException("Output or dictionary.");
        var prepare = engine == "aligned" ? SimdInput.Bind() : null;
        var sessions = new OnnxTop1Session[lanes];
        try
        {
            var buffers = Enumerable.Range(0, lanes).Select(_ => new LineBuffers()).ToArray();
            for (int i = 0; i < lanes; i++)
            {
                sessions[i] = model.CreateTop1Session();
                if (fp32 && !sessions[i].UsesPackedWeights) throw new InvalidOperationException("Expected packed projection.");
            }
            controlledPeakBytes = () => loader.Budget.HighWaterBytes;
            resident = loader.Budget.ReservedBytes - lanes * (sessions[0].WorkspaceBytes + 512);
            Test((i, p) =>
            {
                var b = buffers[i];
                b.Prepare(p, prepare);
                sessions[i].Run(b.Input, b.Ids, b.Scores, skipZeroClassScore: true);
                var r = CtcDecoder.DecodeTop1(b.Ids, b.Scores, labels);
                return (r.Text, r.MeanConfidence);
            });
        }
        finally { foreach (var session in sessions) session?.Dispose(); }
    }
    if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
        throw new InvalidOperationException("Leaked session or model allowance.");
}
else if (engine == "audit")
{
    SimdInput.Audit(input, file);
}
else if (engine == "maomi")
{
    var module = version switch
    {
        "v3-en" or "v3-zh" => PpOcrV3Runtime.Module,
        "v4" => null,
        "v5" => PpOcrV5Runtime.Module,
        _ => PpOcrV6Runtime.Module
    };
    var loader = new ModelLoader(new() { MaxControlledBytes = 4L << 30, MaxCpuConcurrency = lanes, CpuKernels = new() { Mode = CpuKernelMode.Auto, AllowFp32Accumulation = fp32 } }, adapters: new ModelAdapterRegistry(module?.Adapter ?? PpOcrV4Runtime.Adapter));
    using var scheduler = loader.CpuScheduler;
    if (fp32 && !loader.Kernels.UsesFp32Fma) throw new PlatformNotSupportedException("AVX2/FMA is required for this comparison.");
    using var model = loader.Load(Path.Combine(dir, version == "v4" ? "rec-f32.gguf" : "model-f32.gguf"));
    MarkModelLoaded();
    if (version.StartsWith("v3-", StringComparison.Ordinal) && model.Descriptor.Profile != $"maomi.ppocrv3.rec.{version[3..]}.f32.v1")
        throw new InvalidDataException("Incorrect v3 language.");
    resident = loader.Budget.ReservedBytes;
    if (borrowed)
    {
        var sessions = new List<IOcrRecognitionSession>(lanes);
        try
        {
            for (int i = 0; i < lanes; i++)
                sessions.Add(module == null ? model.CreatePpOcrV4RecSession() : module.CreateRecognitionSession(model));
            Test((i, p) =>
            {
                var view = new ImageView(p.Pixels, p.W, p.H, p.W * 3, ImagePixelFormat.Rgb24);
                var result = sessions[i].Run(in view);
                return (result.Text, result.MeanConfidence);
            });
        }
        finally { foreach (var session in sessions) session.Dispose(); }
        if (loader.Budget.ActiveSessions != 0 || loader.Budget.ReservedBytes != resident || scheduler.ActiveCompute != 0)
            throw new InvalidOperationException("Borrowed sessions not released.");
    }
    else
    {
        await using var runtime = new InferenceRuntime(loader.Budget, new() { WorkerCount = lanes, UseDedicatedWorkers = dedicated, MaxSessions = lanes, MaxQueuedTasks = lanes, MaxTerminalRecords = 2 * lanes });
        if (lanes > 1 && Environment.GetEnvironmentVariable("OCR_DIAG") == "1") throw new ArgumentException("Single-lane diagnostics only");
        var probe = Environment.GetEnvironmentVariable("OCR_DIAG") == "1" ? new Probe() : null;
        var sessions = module == null ? null : Enumerable.Range(0, lanes).Select(i => module.CreateSession(runtime, model, observer: probe)).ToArray();
        var v4 = module != null ? null : Enumerable.Range(0, lanes).Select(i => runtime.CreatePpOcrV4RecSession(model)).ToArray();
        controlledPeakBytes = () => loader.Budget.HighWaterBytes;
        Test((i, p) =>
        {
            var view = new ImageView(p.Pixels, p.W, p.H, p.W * 3, ImagePixelFormat.Rgb24);
            var result = pooledInputs
                ? sessions == null
                    ? v4![i].Submit(in view).Completion.GetAwaiter().GetResult()
                    : sessions[i].Submit(in view).Completion.GetAwaiter().GetResult()
                : sessions == null
                    ? v4![i].Submit(PpOcrV4ImageSnapshot.CopyFrom(view)).Completion.GetAwaiter().GetResult()
                    : sessions[i].Submit(PaddleCtcImageSnapshot.CopyFrom(view)).Completion.GetAwaiter().GetResult();
            if (result.Status != InferenceTaskStatus.Completed || result.Output is not { } r) throw new Exception($"{result.Status} {result.Error}");
            return (r.Text, r.MeanConfidence);
        });
        if (probe != null) File.WriteAllLines(file + ".tsv", probe.Log);
    }
}
else throw new ArgumentException("engine");

void MarkModelLoaded()
{
    modelLoadedAt = Stopwatch.GetTimestamp();
    SampleManagedHeap();
}

void SampleManagedHeap() => managedHeapPeakBytes = Math.Max(managedHeapPeakBytes, GC.GetTotalMemory(false));

void Test(Func<int, Row, (string text, float score)> predict)
{
    long loadEndedAt = Stopwatch.GetTimestamp();
    long modelBoundary = modelLoadedAt == 0 ? loadEndedAt : modelLoadedAt;
    double modelLoadMs = Stopwatch.GetElapsedTime(start, modelBoundary).TotalMilliseconds;
    double sessionInitMs = Stopwatch.GetElapsedTime(modelBoundary, loadEndedAt).TotalMilliseconds;
    double load = modelLoadMs + sessionInitMs;
    SampleManagedHeap();
    proc.Refresh();
    double loadCpuMs = (proc.TotalProcessorTime - loadCpuStart).TotalMilliseconds;
    long loadManagedBytes = GC.GetTotalAllocatedBytes(true) - loadAllocationStart;
    long workingSetAfterLoad = proc.WorkingSet64;
    long privateAfterLoad = proc.PrivateMemorySize64;
    TimeSpan firstCpuStart = proc.TotalProcessorTime;
    long firstAllocationStart = GC.GetTotalAllocatedBytes(true);
    long t = Stopwatch.GetTimestamp(); var first = predict(0, input[0]);
    var firstMs = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
    proc.Refresh();
    double firstCpuMs = (proc.TotalProcessorTime - firstCpuStart).TotalMilliseconds;
    long firstManagedBytes = GC.GetTotalAllocatedBytes(true) - firstAllocationStart;
    long workingSetAfterFirst = proc.WorkingSet64;
    long privateAfterFirst = proc.PrivateMemorySize64;
    SampleManagedHeap();
    Console.WriteLine($"{engine} lanes={lanes} load={load:F2} first={firstMs:F2} {first.text} {first.score}");
    using var ready = new CountdownEvent(lanes);
    using var go = new ManualResetEventSlim();
    Thread[] threads = Enumerable.Range(0, lanes).Select(i => new Thread(() =>
    {
        for (int j = 0; j < warm; j++) predict(i, input[(j * lanes + i) % count]);
        ready.Signal(); go.Wait();
        for (int k = i; k < outputs.Length; k += lanes)
        {
            var p = input[k % count];
            var begin = Stopwatch.GetTimestamp();
            var r = predict(i, p);
            var ms = Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
            outputs[k] = new(p.Id, i, ms, r.text, r.score);
        }
    })).ToArray();
    foreach (var th in threads) th.Start();
    ready.Wait(); GC.Collect(); GC.WaitForPendingFinalizers(); GC.Collect();
    SampleManagedHeap();
    proc.Refresh(); var cpu0 = proc.TotalProcessorTime; var bytes0 = GC.GetTotalAllocatedBytes(true);
    long tick = Stopwatch.GetTimestamp(); go.Set(); foreach (var th in threads) th.Join();
    var wallMs = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
    var allocated = GC.GetTotalAllocatedBytes(true) - bytes0; proc.Refresh();
    var cpuMs = (proc.TotalProcessorTime - cpu0).TotalMilliseconds;
    SampleManagedHeap();
    double[] latencies = outputs.Select(x => x.Ms).Order().ToArray();
    var obj = new
    {
        version,
        engine,
        dedicated,
        borrowed,
        pooledInputs,
        fp32,
        resident,
        lanes,
        count,
        repeat,
        warm,
        load,
        modelLoadMs,
        sessionInitMs,
        firstMs,
        loadCpuMs,
        loadManagedBytes,
        managedHeapPeakBytes,
        firstCpuMs,
        firstManagedBytes,
        workingSetBeforeLoad,
        workingSetAfterLoad,
        workingSetAfterFirst,
        privateBeforeLoad,
        privateAfterLoad,
        privateAfterFirst,
        wallMs,
        cpuMs,
        allocated,
        controlledPeakBytes = controlledPeakBytes(),
        peakWorkingSetBytes = proc.PeakWorkingSet64,
        workingSet = proc.WorkingSet64,
        privateBytes = proc.PrivateMemorySize64,
        p50Ms = Median(latencies),
        p95Ms = Percentile(latencies, .95),
        p99Ms = Percentile(latencies, .99),
        backend = "cpu",
        gpuPeakMiB = (double?)null,
        affinity = (long)proc.ProcessorAffinity,
        logical = Environment.ProcessorCount,
        framework = RuntimeInformation.FrameworkDescription,
        avx2 = Avx2.IsSupported,
        utc = DateTime.UtcNow,
        outputs
    };
    File.WriteAllText(file, JsonSerializer.Serialize(obj));
    Console.WriteLine($"{outputs.Length} samples {wallMs:F1} ms wall, {cpuMs:F1} ms CPU, {outputs.Length * 1000 / wallMs:F2} lines/s");
}

static double Median(double[] values)
{
    int middle = values.Length / 2;
    return values.Length % 2 == 0 ? (values[middle - 1] + values[middle]) / 2 : values[middle];
}

static double Percentile(double[] values, double percentile) => values[Math.Clamp((int)Math.Ceiling(values.Length * percentile) - 1, 0, values.Length - 1)];

record Row(string Id, int W, int H, byte[] Pixels);
record Result(string Id, int Lane, double Ms, string Text, float Score);


sealed class Probe : PaddleCtcObserver
{
    public readonly List<string> Log = new();
    private long last; private int index;
    public override void AfterPreprocess() { index = 0; last = Stopwatch.GetTimestamp(); }
    public override void Node(string name, ReadOnlySpan<float> values)
    {
        double ms = Stopwatch.GetElapsedTime(last).TotalMilliseconds;
        Log.Add($"{index++}\t{name}\t{ms:F6}");
        last = Stopwatch.GetTimestamp();
    }
}
