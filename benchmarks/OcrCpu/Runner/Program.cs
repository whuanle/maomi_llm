using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV3;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
using Maomi.LLM.Runtime.Onnx;

if (args.Length != 9) throw new ArgumentException("mode manifest split out rec det workers fp32 version");
var (mode, manifest, split, output) = (args[0], args[1], args[2], args[3]);
int workers = int.Parse(args[6]);
// Detector thread budgets can be below the request count. Pre-admit a worker
// per independent session instead of measuring ThreadPool hill climbing.
if (Environment.GetEnvironmentVariable("OCR_MIN_WORKERS") == "1")
{
    ThreadPool.GetMinThreads(out var min, out var io);
    ThreadPool.SetMinThreads(Math.Max(workers, min), io);
}
bool fp32 = bool.Parse(args[7]);
int permits = mode == "det-net" && Environment.GetEnvironmentVariable("OCR_DET_PERMITS") is string limit
    ? int.Parse(limit) : workers;
if (permits < workers || permits > 64) throw new ArgumentOutOfRangeException(nameof(permits));
bool export = mode.StartsWith("export-");
bool network = mode.EndsWith("-net");
bool pages = mode is "page" or "pixels" or "export-det" or "det-net";
bool rec = !pages || mode == "page";
const int side = 640;
var root = Path.GetDirectoryName(Path.GetFullPath(manifest))!;
var format = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
var inputs = File.ReadLines(manifest).Select(s => JsonSerializer.Deserialize<Sample>(s, format)!)
    .Where(s => export || s.Split == "warm" || s.Split == split).ToArray();
Directory.CreateDirectory(output);
foreach (var item in inputs)
{
    item.Path = Path.GetFullPath(item.Path, root);
    if (network)
    {
        using var file = File.OpenRead(item.Path);
        if (file.Length % sizeof(float) != 0) throw new InvalidDataException(item.Id);
        var tensor = GC.AllocateUninitializedArray<float>(checked((int)(file.Length / sizeof(float))));
        var bytes = MemoryMarshal.AsBytes(tensor.AsSpan());
        file.ReadExactly(bytes);
        if (!Convert.ToHexString(SHA256.HashData(bytes)).Equals(item.Sha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException(item.Id);
        item.Tensor = tensor;
        continue;
    }
    byte[] raw = File.ReadAllBytes(item.Path);
    if (!Convert.ToHexString(SHA256.HashData(raw)).Equals(item.Sha256, StringComparison.OrdinalIgnoreCase))
        throw new InvalidDataException(item.Id);
    if (mode is "pixels" or "crop") item.Image = OcrImage.Load(raw);
}
var warm = inputs.Where(s => s.Split == "warm").ToArray();
var cases = inputs.Where(s => export || s.Split == split).ToArray();
if (warm.Length == 0 || cases.Length == 0) throw new InvalidDataException("Missing split");
var process = Process.GetCurrentProcess();
var module = args[8] switch
{
    "v3" => PpOcrV3Runtime.Module, "v5" => PpOcrV5Runtime.Module,
    "v4" when fp32 && !network => Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32.PpOcrV4Fp32Runtime.Module,
    "v6" => PpOcrV6Runtime.Module, "v4" or "svtr" => null, _ => throw new ArgumentException()
};
var timer = Stopwatch.StartNew();
var loader = new ModelLoader(new()
{
    MaxControlledBytes = 2048L << 20, MaxCpuConcurrency = permits, MaxSessions = workers,
    CpuKernels = new() { AllowFp32Accumulation = fp32 }
}, adapters: new ModelAdapterRegistry(module?.Adapter ?? PpOcrV4Runtime.Adapter));
var model = rec && !export && args[8] != "svtr" ? loader.Load(args[4]) : null;
var readers = Enumerable.Range(0, workers).Select(_ => model != null ?
    module?.CreateRecognitionSession(model) ?? model.CreatePpOcrV4RecSession() :
    args[8] == "svtr" ? PpOcrV6Runtime.Load(args[4]) : null).ToArray();
var detectors = Enumerable.Range(0, workers).Select(_ => pages && !network ?
    PpOcrV6Runtime.LoadDetector(args[5], side) : null).ToArray();
var detModel = mode == "det-net" ? Maomi.LLM.Runtime.Models.Ocr.PpOcrV6.Tiny.Det.Fp32.TinyDetectorFp32.Load(loader, args[5]) : null;
var sessions = Enumerable.Range(0, workers).Select(_ => detModel?.CreateSession()).ToArray();
#if OCR_REUSE_RGB
// Only file-to-result modes borrow pixels. Each synchronous worker finishes
// every crop before its next decode. Never overwrite the predecoded fixtures.
bool reuseRgb = (mode is "page" or "line") && Environment.GetEnvironmentVariable("OCR_REUSE_RGB") == "1";
byte[][] rgb = reuseRgb
    ? Enumerable.Range(0, workers).Select(_ => GC.AllocateUninitializedArray<byte>(16 << 20)).ToArray()
    : [];
#endif
var loadMs = timer.Elapsed.TotalMilliseconds;
var buffers = Enumerable.Range(0, workers).Select(_ => network ? new float[pages ? side*side : 40*6625] : []).ToArray();
bool dump = network && Environment.GetEnvironmentVariable("OCR_DUMP") == "1";
var results = new Result[cases.Length];
var files = new object[cases.Length];
if (export || dump) Directory.CreateDirectory(Path.Combine(output, "output"));
var first = Run(warm[0], 0, -1);
foreach (var item in warm.Skip(1)) Run(item, 0, -1);
if (first.Error != null) throw new InvalidOperationException(first.Error);
long controlled = loader.Budget.ReservedBytes;
var cpu = process.TotalProcessorTime;
long allocation = GC.GetTotalAllocatedBytes(true);
int[] gc = [GC.CollectionCount(0), GC.CollectionCount(1), GC.CollectionCount(2)];
int next = -1;
timer.Restart();
Parallel.For(0, workers, new ParallelOptions { MaxDegreeOfParallelism = workers }, w =>
{
    while (true)
    {
        int i = Interlocked.Increment(ref next);
        if (i >= cases.Length) break;
        results[i] = Run(cases[i], w, i);
    }
});
var seconds = timer.Elapsed.TotalSeconds;
allocation = GC.GetTotalAllocatedBytes(true) - allocation;
var cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
for (int i=0; i<3; i++) gc[i] = GC.CollectionCount(i) - gc[i];
process.Refresh();
var working = process.WorkingSet64;
var peak = process.PeakWorkingSet64;
foreach (var session in sessions) session?.Dispose();
detModel?.Dispose();
foreach (var reader in readers) reader?.Dispose();
foreach (var detector in detectors) detector?.Dispose();
model?.Dispose();
loader.CpuScheduler.Dispose();
var remaining = loader.Budget.ReservedBytes;
var success = results.Count(r => r.Error == null);
var summary = new
{
    mode, split, workers, permits, highWater = loader.CpuScheduler.HighWaterCompute, fp32, version=args[8], loadMs, firstMs=first.Ms, seconds, cpuMs,
#if OCR_REUSE_RGB
    reuseRgb, rgbCapacityBytes = (long)rgb.Length * (16 << 20),
#endif
    success, count = cases.Length, rate=success/seconds, cores=cpuMs/seconds/1000,
    working, peak, allocation, controlled, remaining, gc, os=Environment.OSVersion.ToString(),
    runtime=Environment.Version.ToString(), processors=Environment.ProcessorCount,
    avx2=Avx2.IsSupported, fma=Fma.IsSupported, avx512=Avx512F.IsSupported, vnni=AvxVnni.IsSupported
};
Console.WriteLine(JsonSerializer.Serialize(summary));
File.WriteAllText(Path.Combine(output,"summary.json"), JsonSerializer.Serialize(summary));
File.WriteAllLines(Path.Combine(output,"rows.jsonl"), results.Select(r => JsonSerializer.Serialize(r,format)));
if (export) File.WriteAllLines(Path.Combine(output,"manifest.jsonl"), files.Select(f=>JsonSerializer.Serialize(f,format)));
if (remaining != 0 || success != cases.Length) Environment.ExitCode = 2;

Result Run(Sample item, int worker, int index)
{
    var row = new Result(item.Id);
    long begin = Stopwatch.GetTimestamp();
    try
    {
        if (network)
        {
            if (pages) sessions[worker]!.Run(item.Tensor!, buffers[worker]);
#if OCR_NETWORK
            else ((PpOcrV4RecSession)readers[worker]!).RunNetwork(item.Tensor!, buffers[worker]);
#else
            else throw new InvalidOperationException("Build network variant first");
#endif
            row.Ms = Elapsed(begin);
            if (dump && index >= 0) Save(buffers[worker], []);
            return row;
        }
        var image = item.Image;
        if (image == null)
        {
            var raw = File.ReadAllBytes(item.Path);
            row.ReadMs = Elapsed(begin);
            long decode = Stopwatch.GetTimestamp();
#if OCR_REUSE_RGB
            image = reuseRgb ? OcrImage.LoadInto(raw, rgb[worker]) : OcrImage.Load(raw);
#else
            image = OcrImage.Load(raw);
#endif
            row.DecodeMs = Elapsed(decode);
        }
        if (!pages)
        {
            var line = LineFit.Prepare(image);
            row.Effective = line.Width == 320 && line.Height == 48 ? 320 : (line.Width*48+line.Height-1)/line.Height;
            if (export)
            {
                float[] tensor = new float[3*48*320];
                PaddleCtcPreprocessor.Prepare48x320(line,new byte[tensor.Length],tensor);
                if (index >= 0) Save(tensor, [1,3,48,320]);
            }
            else
            {
                long t = Stopwatch.GetTimestamp();
                var value = readers[worker]!.Run(line);
                row.RecMs = Elapsed(t);
                row.Text = value.Text;
                row.Confidence = value.MeanConfidence;
                row.Ids = value.CharacterIds;
                row.Scores = value.Probabilities;
            }
        }
        else
        {
            long t = Stopwatch.GetTimestamp();
            var detector = detectors[worker]!;
            var boxes = detector.Detect(image.AsView());
            row.DetMs = Elapsed(t);
            if (export && index >= 0)
            {
                var input = typeof(PpOcrV6Detector).GetField("_input",BindingFlags.NonPublic|BindingFlags.Instance)!;
                Save((float[])input.GetValue(detector)!, [1,3,side,side]);
            }
            row.Boxes = new Box[boxes.Count];
            for (int i = 0; i < boxes.Count; i++)
            {
                var b = boxes[i];
                int width = (b.Width*48+b.Height-1)/b.Height;
                OcrRecResult? value = null;
                if (rec)
                {
                    t = Stopwatch.GetTimestamp();
                    var crop = image.Crop(b.X,b.Y,b.Width,b.Height);
                    var view = LineFit.Prepare(crop);
                    row.CropMs += Elapsed(t);
                    t = Stopwatch.GetTimestamp();
                    value = readers[worker]!.Run(view);
                    row.RecMs += Elapsed(t);
                }
                row.Boxes[i] = new(b.X,b.Y,b.Width,b.Height,b.Score,width,value?.Text,value?.MeanConfidence);
            }
        }
    }
    catch (Exception e) { row.Error = e.ToString(); }
    row.Ms = Elapsed(begin);
    return row;

    void Save(float[] values, int[] shape)
    {
        string path = $"output/{index:D6}.bin";
        var bytes = MemoryMarshal.AsBytes(values.AsSpan());
        File.WriteAllBytes(Path.Combine(output,path),bytes);
        files[index] = new {item.Id, item.Split, path, shape, sha256=Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant()};
    }
}
static double Elapsed(long start) => Stopwatch.GetElapsedTime(start).TotalMilliseconds;
sealed class Sample
{
    public required string Id { get; init; }
    public required string Path { get; set; }
    public required string Sha256 { get; init; }
    public required string Split { get; init; }
    public OcrImage? Image { get; set; }
    public float[]? Tensor { get; set; }
}
sealed record Box(int X,int Y,int Width,int Height,float Score,int RawWidth,string? Text,float? Confidence);
sealed class Result(string id)
{
    public string Id { get; } = id;
    public double Ms { get; set; }
    public string? Error { get; set; }
    public double ReadMs { get; set; }
    public double DecodeMs { get; set; }
    public double DetMs { get; set; }
    public double RecMs { get; set; }
    public double CropMs { get; set; }
    public int Effective { get; set; }
    public string? Text { get; set; }
    public float? Confidence { get; set; }
    public IReadOnlyList<int>? Ids { get; set; }
    public IReadOnlyList<float>? Scores { get; set; }
    public Box[]? Boxes { get; set; }
}
