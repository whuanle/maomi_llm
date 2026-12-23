using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.Json;
using Maomi.LLM.Image;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args is ["--video-tensors", var directory])
{
    // Benchmark IPC. Each request is one FP32 CHW frame, each reply a JSON box array.
    using var videoModel = YoloRuntime.Load(directory);
    using var videoSession = videoModel.CreateSession();
    using var input = Console.OpenStandardInput();
    var frame = new float[3 * 640 * 640];
    var bytesIn = MemoryMarshal.AsBytes(frame.AsSpan());
    while (input.Read(bytesIn[..1]) == 1)
    {
        input.ReadExactly(bytesIn[1..]);
        var detections = videoSession.DetectNchw(frame, 1920, 1080);
        Console.WriteLine(JsonSerializer.Serialize(detections));
    }
    return;
}

if (args.Length < 8)
    throw new ArgumentException("model dataset list output engine threads workers limit [confidence iou decoder dumpCount]");
string root = args[1];
string output = args[3];
string engine = args[4];
int threads = int.Parse(args[5]);
int workers = int.Parse(args[6]);
int limit = int.Parse(args[7]);
var options = new YoloOptions
{
    ConfidenceThreshold = args.Length > 8 ? float.Parse(args[8]) : 0.25f,
    IouThreshold = args.Length > 9 ? float.Parse(args[9]) : 0.45f
};
string decoder = args.Length > 10 ? args[10] : "skia";
int dumpCount = args.Length > 11 ? int.Parse(args[11]) : 0;
Directory.CreateDirectory(output);
var files = File.ReadLines(Path.Combine(root, args[2])).Take(limit).ToArray();
if (files.Length != limit || files.Distinct(StringComparer.Ordinal).Count() != limit)
    throw new InvalidDataException("The input list must contain the requested number of distinct images.");
var warmup = File.ReadLines(Path.Combine(root, "warm0.txt")).ToArray();
byte[] ReadImage(string name) => File.ReadAllBytes(Path.Combine(root, "val2017", name));
var bytes = files.Select(ReadImage).ToArray();
if (engine == "export")
{
    var preprocessor = new YoloPreprocessor();
    var tensor = new float[3 * 640 * 640];
    for (int i = 0; i < files.Length; i++)
    {
        var pixels = SkiaImageDecoder.Decode(bytes[i], ImagePixelFormat.Rgb24);
        var image = new YoloImage(pixels.Pixels.Span, pixels.Width, pixels.Height, pixels.StrideBytes);
        preprocessor.Prepare(in image, 640, tensor, default);
        File.WriteAllBytes(Path.Combine(output, files[i] + ".input"), MemoryMarshal.AsBytes(tensor.AsSpan()));
    }
    return;
}
var rows = new Sample[files.Length];
var process = Process.GetCurrentProcess();
var budget = new MemoryBudget(2L << 30, workers, threads);
using var scheduler = budget.CpuScheduler;
var start = Stopwatch.GetTimestamp();
using var model = engine switch
{
    "ort" => YoloOnnxRuntime.Load(args[0], new() { IntraOpNumThreads = threads, MaxSessions = workers }),
    "managed" => YoloRuntime.LoadWithOptions(args[0], new()
    {
        MaxControlledBytes = budget.CapacityBytes,
        MaxCpuConcurrency = threads,
        MaxSessions = workers,
        CpuKernels = new() { AllowFp32Accumulation = true }
    }, budget),
    _ => throw new ArgumentException(engine)
};
double loadMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
var phases = Enumerable.Range(0, workers).Select(_ => new Phases()).ToArray();
var sessions = phases.Select(phase => model.CreateSession(phase)).ToArray();
var buffers = sessions.Select(_ => decoder is "turbo" or "scaled" ? new float[3 * 640 * 640] : []).ToArray();
var reusable = sessions.Select(_ => decoder == "reuse" ? new byte[16 << 20] : []).ToArray();
double sessionMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds - loadMs;
Sample Detect(int worker, string name, byte[] encoded)
{
    var session = sessions[worker];
    var times = phases[worker];
    long begin = Stopwatch.GetTimestamp();
    YoloBox[] boxes;
    bool scaled = false;
    double decodeMs;
    if (decoder == "adapter")
    {
        boxes = (YoloBox[])session.Detect(encoded, options);
        decodeMs = Stopwatch.GetElapsedTime(begin).TotalMilliseconds - times.Pre - times.Inference - times.Post;
    }
    else if (decoder == "reuse")
    {
        var view = SkiaImageDecoder.DecodeInto(encoded, reusable[worker], ImagePixelFormat.Rgb24);
        decodeMs = Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
        var image = new YoloImage(view.Pixels, view.Width, view.Height, view.StrideBytes);
        boxes = session.Detect(in image, options);
    }
    else if (decoder == "skia")
    {
        var pixels = SkiaImageDecoder.Decode(encoded, ImagePixelFormat.Rgb24);
        decodeMs = Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
        var image = new YoloImage(pixels.Pixels.Span, pixels.Width, pixels.Height, pixels.StrideBytes);
        boxes = session.Detect(in image, options);
    }
    else
    {
        if (decoder is not ("turbo" or "scaled")) throw new ArgumentException(decoder);
        var image = TurboJpegImageDecoder.DecodeToNchw(encoded, buffers[worker], 640, 640, decoder == "scaled");
        decodeMs = Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
        scaled = image.IsScaled;
        boxes = session.DetectNchw(buffers[worker], image.Layout.SourceWidth, image.Layout.SourceHeight, options);
    }
    double elapsed = Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
    return new Sample(name, worker, elapsed, decodeMs, times.Pre, times.Inference, times.Post, scaled, boxes);
}
try
{
    if (decoder == "raw")
    {
        if (workers != 1) throw new ArgumentException("Raw profiling uses one session.");
        var raw = GetInference(sessions[0]);
        var inputs = files.Select(name => File.ReadAllBytes(Path.Combine("artifacts/tensors", name + ".input"))).ToArray();
        foreach (var warm in warmup)
        {
            var tensor = File.ReadAllBytes(Path.Combine("artifacts/tensors", warm + ".input"));
            tensor.CopyTo(MemoryMarshal.AsBytes(raw.Input.Span));
            raw.Run(default);
        }
        var timings = new double[files.Length];
        var rawCpu = process.TotalProcessorTime;
        var rawStart = Stopwatch.GetTimestamp();
        for (int i = 0; i < files.Length; i++)
        {
            inputs[i].CopyTo(MemoryMarshal.AsBytes(raw.Input.Span));
            long begin = Stopwatch.GetTimestamp();
            raw.Run(default);
            timings[i] = Stopwatch.GetElapsedTime(begin).TotalMilliseconds;
        }
        double duration = Stopwatch.GetElapsedTime(rawStart).TotalSeconds;
        var result = new { engine, threads, workers, loadMs, sessionMs, samples = files.Length,
            cpuMs = (process.TotalProcessorTime - rawCpu).TotalMilliseconds,
            seconds = duration, fps = files.Length / duration, peakBytes = process.PeakWorkingSet64 };
        File.WriteAllText(Path.Combine(output, "summary.json"), JsonSerializer.Serialize(result));
        using var rawCsv = new StreamWriter(Path.Combine(output, "samples.csv"));
        rawCsv.WriteLine("file,infer_ms");
        for (int i = 0; i < files.Length; i++)
        {
            rawCsv.WriteLine($"{files[i]},{timings[i]}");
            if (i >= dumpCount) continue;
            inputs[i].CopyTo(MemoryMarshal.AsBytes(raw.Input.Span));
            raw.Run(default);
            File.WriteAllBytes(Path.Combine(output, files[i] + ".output"), MemoryMarshal.AsBytes(raw.Output.Span));
        }
        Console.WriteLine($"{output} {result.fps:F2} img/s");
        return;
    }

    double firstMs = Detect(0, warmup[0], ReadImage(warmup[0])).Ms;
    for (int i = 1; i < Math.Max(workers + 1, warmup.Length); i++)
        Detect(i % workers, warmup[i % warmup.Length], ReadImage(warmup[i % warmup.Length]));
    for (int i = 0; i < Math.Min(dumpCount, files.Length); i++)
    {
        Detect(0, files[i], bytes[i]);
        var inference = GetInference(sessions[0]);
        string prefix = Path.Combine(output, files[i]);
        File.WriteAllBytes(prefix + ".input", MemoryMarshal.AsBytes(inference.Input.Span));
        File.WriteAllBytes(prefix + ".output", MemoryMarshal.AsBytes(inference.Output.Span));
    }

    int next = -1;
    var collections = Enumerable.Range(0, 3).Select(GC.CollectionCount).ToArray();
    long allocated = GC.GetTotalAllocatedBytes(true);
    var cpu = process.TotalProcessorTime;
    start = Stopwatch.GetTimestamp();
    Parallel.For(0, workers, new ParallelOptions { MaxDegreeOfParallelism = workers }, worker =>
    {
        int i;
        while ((i = Interlocked.Increment(ref next)) < files.Length)
            rows[i] = Detect(worker, files[i], bytes[i]);
    });
    double seconds = Stopwatch.GetElapsedTime(start).TotalSeconds;
    double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
    long allocatedBytes = GC.GetTotalAllocatedBytes(true) - allocated;
    var summary = new
    {
        engine, decoder, threads, workers, options, args, loadMs, sessionMs, firstMs,
        framework = RuntimeInformation.FrameworkDescription, visibleCpus = Environment.ProcessorCount,
        samples = files.Length, seconds, fps = files.Length / seconds, cpuMs, allocatedBytes,
        gc = Enumerable.Range(0, 3).Select(i => GC.CollectionCount(i) - collections[i]).ToArray(),
        peakBytes = process.PeakWorkingSet64, controlledPeak = budget.HighWaterBytes,
        scaled = rows.Count(r => r.Scaled)
    };
    File.WriteAllText(Path.Combine(output, "summary.json"), JsonSerializer.Serialize(summary));
    using var results = new StreamWriter(Path.Combine(output, "boxes.jsonl"));
    using var csv = new StreamWriter(Path.Combine(output, "samples.csv"));
    csv.WriteLine("file,worker,ms,decode_ms,pre_ms,infer_ms,post_ms,scaled,count");
    foreach (var row in rows)
    {
        csv.WriteLine($"{row.File},{row.Worker},{row.Ms},{row.Decode},{row.Pre},{row.Infer},{row.Post},{row.Scaled},{row.Boxes.Length}");
        results.WriteLine(JsonSerializer.Serialize(row));
    }
    Console.WriteLine($"{output} {files.Length / seconds:F2} img/s, {cpuMs / files.Length:F2} CPU ms/image");
}
finally
{
    foreach (var session in sessions) session.Dispose();
}

[UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_inference")]
static extern ref IYoloInferenceSession GetInference(YoloSession session);

internal sealed record Sample(string File, int Worker, double Ms, double Decode, double Pre,
    double Infer, double Post, bool Scaled, YoloBox[] Boxes);

internal sealed class Phases : IYoloDetectionPhaseObserver
{
    public double Pre, Inference, Post;
    public void PreprocessCompleted(long elapsedTicks) => Pre = elapsedTicks / 10000d;
    public void InferenceCompleted(long elapsedTicks) => Inference = elapsedTicks / 10000d;
    public void PostprocessCompleted(long elapsedTicks) => Post = elapsedTicks / 10000d;
}
