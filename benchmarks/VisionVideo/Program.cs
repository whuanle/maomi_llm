using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

CultureInfo.DefaultThreadCurrentCulture = CultureInfo.InvariantCulture;
var parameters = args.Chunk(2).ToDictionary(pair => pair[0], pair => pair[1]);
int Number(string key, int fallback) => parameters.TryGetValue(key, out string? value) ? int.Parse(value) : fallback;
string input = parameters["--input"];
string output = parameters["--output"];
string modelPath = parameters["--model"];
bool live = input.StartsWith("rtsp://", StringComparison.Ordinal);
int streams = Number("--streams", 1);
int duration = Number("--seconds", live ? 60 : 0);
int threads = Number("--threads", Math.Min(4, Environment.ProcessorCount));
int limit = Number("--frames", 0);
int delay = Number("--consumer-ms", 0);
int warmup = Number("--warmup", 3);
int width = Number("--width", 1920);
int height = Number("--height", 1080);
int sample = Number("--fps", 0);
bool details = Number("--boxes", 0) == 1;
string mode = parameters.GetValueOrDefault("--mode", "detect");
if (mode is not ("detect" or "rgb" or "tensor") || streams < 1 || (live && duration <= 0))
    throw new ArgumentException("Specify --mode detect|rgb|tensor, positive streams, and a live duration.");
Directory.CreateDirectory(output);
using var process = Process.GetCurrentProcess();
if (parameters.TryGetValue("--mask", out string? mask) && (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()))
    process.ProcessorAffinity = (nint)Convert.ToInt64(mask, 16);
ThreadPool.GetMinThreads(out int workers, out int io);
ThreadPool.SetMinThreads(Math.Max(workers, streams * 2 + threads + 2), io);
var decoder = new FfmpegVideoOptions
{
    DecoderThreads = Number("--decoder-threads", 1),
    MaximumWidth = width,
    MaximumHeight = height,
    MaximumAnalyzeDuration = TimeSpan.FromMilliseconds(Number("--probe-ms", live ? 150 : 5000)),
};
var video = new YoloVideoOptions
{
    Mode = live ? YoloVideoMode.Live : YoloVideoMode.Offline,
    TargetFramesPerSecond = sample == 0 ? null : sample,
    MaximumQueuedFrames = Number("--queue", 1),
    MaximumFrameAge = TimeSpan.FromMilliseconds(Number("--age-ms", 750)),
};
var load = Stopwatch.StartNew();
using var native = FfmpegNativeLibrary.Initialize(AppContext.BaseDirectory,
    OperatingSystem.IsWindows() ? "win-x64" : "linux-x64");
double nativeMs = load.Elapsed.TotalMilliseconds;
load.Restart();
using var model = mode == "detect" ? YoloRuntime.LoadWithOptions(modelPath, new EngineOptions
{
    MaxControlledBytes = Math.Max(512, streams * 192L) << 20,
    MaxSessions = Math.Max(streams, 4),
    MaxCpuConcurrency = threads,
    CpuKernels = new() { AllowFp32Accumulation = true },
}) : null;
double loadMs = load.Elapsed.TotalMilliseconds;
double firstMs = 0;
if (model != null && warmup > 0)
{
    using var warm = model.CreateSession();
    var bytes = new byte[640 * 640 * 3];
    var image = new YoloImage(bytes, 640, 640, 640 * 3);
    for (int i = 0; i < warmup; ++i)
    {
        long start = Stopwatch.GetTimestamp();
        warm.Detect(image);
        if (i == 0) firstMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    }
}
var tokenSource = new CancellationTokenSource();
using var monitorStop = new CancellationTokenSource();
var allocated = GC.GetTotalAllocatedBytes(true);
int[] collections = [GC.CollectionCount(0), GC.CollectionCount(1), GC.CollectionCount(2)];
TimeSpan cpu = process.TotalProcessorTime;
var wall = Stopwatch.StartNew();
if (duration > 0) tokenSource.CancelAfter(TimeSpan.FromSeconds(duration));
var monitor = Task.Run(async () =>
{
    using var log = new StreamWriter(Path.Combine(output, "memory.csv")) { AutoFlush = true };
    log.WriteLine("seconds,cpu_ms,working_set,private_bytes,managed_live,allocated,threads");
    while (!monitorStop.IsCancellationRequested)
    {
        process.Refresh();
        log.WriteLine($"{wall.Elapsed.TotalSeconds:F4},{(process.TotalProcessorTime - cpu).TotalMilliseconds:F3},{process.WorkingSet64},{process.PrivateMemorySize64},{GC.GetTotalMemory(false)},{GC.GetTotalAllocatedBytes() - allocated},{process.Threads.Count}");
        try { await Task.Delay(1000, monitorStop.Token); }
        catch (OperationCanceledException) when (monitorStop.IsCancellationRequested) { break; }
    }
});
Camera[] cameras;
try
{
    cameras = await Task.WhenAll(Enumerable.Range(0, streams).Select(id => Task.Run(() => Run(id, tokenSource.Token))));
}
finally
{
    wall.Stop();
    monitorStop.Cancel();
    await monitor;
    tokenSource.Dispose();
}
double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
long bytesAllocated = GC.GetTotalAllocatedBytes(true) - allocated;
int[] gc = [GC.CollectionCount(0) - collections[0], GC.CollectionCount(1) - collections[1],
            GC.CollectionCount(2) - collections[2]];
process.Refresh();
string hash = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(Path.Combine(modelPath, "yolov8n.onnx"))));
var report = new Report(parameters, Environment.Version.ToString(), RuntimeInformation.OSDescription,
    RuntimeFeature.IsDynamicCodeCompiled, hash, nativeMs, loadMs, firstMs, wall.Elapsed.TotalSeconds,
    cpuMs, bytesAllocated, gc, process.PeakWorkingSet64, cameras);
File.WriteAllText(Path.Combine(output, "summary.json"), JsonSerializer.Serialize(report, JsonModel.Default.Report));
Console.WriteLine($"{mode} {streams} x {input} {wall.Elapsed.TotalSeconds:F3}s CPU={cpuMs:F1}ms output={cameras.Sum(c => c.Output)} frames ({cameras.Sum(c => c.Output) / wall.Elapsed.TotalSeconds:F3}/s)");
if (cameras.Any(c => c.Error != null || c.Output == 0 || c.Statistics is { CurrentOwnedFrames: not 0 } or { CurrentOwnedBytes: not 0 }))
    Environment.ExitCode = 1;

async Task<Camera> Run(int id, CancellationToken token)
{
    var phases = new Phases();
    string url = input.Replace("{id}", id.ToString(), StringComparison.Ordinal);
    using var log = new StreamWriter(Path.Combine(output, $"frames-{id}.csv"));
    using var boxes = details ? new StreamWriter(Path.Combine(output, $"boxes-{id}.csv")) : null;
    boxes?.WriteLine("epoch,sequence,class,confidence,x,y,width,height");
    log.WriteLine("seconds,event,epoch,sequence,pts,queue_ms,processing_ms,detect_ms,age_ms,boxes,monotonic_ns,pts_seconds");
    double opened = 0;
    long count = 0;
    string? error = null;
    YoloVideoStatistics? stats = null;
    double? nominal = null;
    YoloVideoGeometry? geometry = null;
    try
    {
        await using var source = live
            ? await FfmpegVideoSource.ConnectRtspAsync(new Uri(url), new FfmpegRtspOptions
                { Decoder = decoder, ApplyJitter = false }, phases, token)
            : await FfmpegVideoSource.OpenFileAsync(url, decoder, phases, token);
        nominal = source.Info.NominalFramesPerSecond;
        geometry = source.Info.Geometry;
        opened = wall.Elapsed.TotalMilliseconds;
        if (model is null)
        {
            var tensor = new float[3 * 640 * 640];
            var preprocessor = new YoloPreprocessor();
            while (true)
            {
                var item = await source.ReadAsync(token);
                if (item.Kind == YoloVideoReadKind.EndOfStream) break;
                using var frame = item.Frame;
                if (frame == null) continue;
                if (mode == "tensor")
                {
                    long begin = Stopwatch.GetTimestamp();
                    var view = frame.GetImageView();
                    var image = new YoloImage(view.Pixels, view.Width, view.Height, view.StrideBytes);
                    preprocessor.Prepare(image, 640, tensor, token);
                    phases.PreprocessCompleted(Stopwatch.GetElapsedTime(begin).Ticks);
                }
                log.WriteLine($"{wall.Elapsed.TotalSeconds:F6},Frame,{frame.Info.ConnectionEpoch},{frame.Info.SequenceNumber},{frame.Info.PresentationTimestamp?.RawValue},,,,,,,{frame.Info.PresentationTimestamp?.SecondsFromEpoch:R}");
                if (++count == limit) break;
            }
        }
        else
        {
            await using var session = YoloVideoSession.Create(model, phases, phases);
            try
            {
                await foreach (var item in session.ProcessAsync(source, video, token))
                {
                    if (item.Transition is { } transition)
                    {
                        log.WriteLine($"{wall.Elapsed.TotalSeconds:F6},{transition.Kind},{transition.ConnectionEpoch},,,,,,,,,");
                        continue;
                    }
                    var result = item.Frame!;
                    var info = result.Frame;
                    long now = Stopwatch.GetTimestamp();
                    double age = Stopwatch.GetElapsedTime(info.MonotonicArrivalTicks, now).TotalMilliseconds;
                    long monotonicNs = (long)(now * (1e9 / Stopwatch.Frequency));
                    log.WriteLine($"{wall.Elapsed.TotalSeconds:F6},Frame,{info.ConnectionEpoch},{info.SequenceNumber},{info.PresentationTimestamp?.RawValue},{result.QueueDelay.TotalMilliseconds:F4},{result.ProcessingDuration.TotalMilliseconds:F4},{result.DetectDuration.TotalMilliseconds:F4},{age:F4},{result.Boxes.Length},{monotonicNs},{info.PresentationTimestamp?.SecondsFromEpoch:R}");
                    if (boxes != null)
                    {
                        foreach (var box in result.Boxes)
                            boxes.WriteLine($"{info.ConnectionEpoch},{info.SequenceNumber},{box.ClassId},{box.Confidence:R},{box.X:R},{box.Y:R},{box.Width:R},{box.Height:R}");
                    }
                    if (++count == limit) break;
                    if (delay > 0) await Task.Delay(delay, token);
                }
            }
            finally { stats = session.Statistics; }
        }
    }
    catch (OperationCanceledException) when (token.IsCancellationRequested) { }
    catch (Exception exception)
    {
        error = exception.ToString();
        Console.Error.WriteLine(error);
    }
    return new Camera(id, opened, nominal, geometry, count, stats, phases, error);
}

internal sealed record Report(Dictionary<string, string> Parameters, string Runtime, string OS,
    bool Jit, string ModelSha256, double NativeMs, double LoadMs, double FirstWarmupMs, double Seconds,
    double CpuMs, long Allocated, int[] Collections, long PeakWorkingSet, Camera[] Cameras);
internal sealed record Camera(int Id, double OpenedMs, double? NominalFps, YoloVideoGeometry? Geometry,
    long Output, YoloVideoStatistics? Statistics, Phases Phases, string? Error);

internal sealed class Phases : IFfmpegVideoPhaseObserver, IYoloVideoPhaseObserver, IYoloDetectionPhaseObserver
{
    public long Decoded { get; private set; }
    public long Converted { get; private set; }
    public double ReadDecodeMs { get; private set; }
    public double ConvertMs { get; private set; }
    public long Inferred { get; private set; }
    public double PreprocessMs { get; private set; }
    public double InferenceMs { get; private set; }
    public double PostprocessMs { get; private set; }
    public void DecodeCompleted(long sequenceNumber, long elapsedTicks)
    {
        ++Decoded;
        ReadDecodeMs += TimeSpan.FromTicks(elapsedTicks).TotalMilliseconds;
    }
    public void ConvertCompleted(long sequenceNumber, long elapsedTicks)
    {
        ++Converted;
        ConvertMs += TimeSpan.FromTicks(elapsedTicks).TotalMilliseconds;
    }
    public void PreprocessCompleted(long elapsedTicks) => PreprocessMs += TimeSpan.FromTicks(elapsedTicks).TotalMilliseconds;
    public void InferenceCompleted(long elapsedTicks)
    {
        ++Inferred;
        InferenceMs += TimeSpan.FromTicks(elapsedTicks).TotalMilliseconds;
    }
    public void PostprocessCompleted(long elapsedTicks) => PostprocessMs += TimeSpan.FromTicks(elapsedTicks).TotalMilliseconds;
    public void QueueWaitAndAgeAccounted(long sequenceNumber, TimeSpan elapsed) { }
    public void BorrowedImageViewCompleted(long sequenceNumber, TimeSpan elapsed) { }
}

[JsonSerializable(typeof(Report))]
[JsonSourceGenerationOptions(WriteIndented = true)]
internal partial class JsonModel : JsonSerializerContext;
