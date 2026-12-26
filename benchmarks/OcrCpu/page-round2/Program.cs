using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.Indra;
using Maomi.LLM.Runtime.Models.Ocr.Pleias;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

if (args.Length != 5) throw new ArgumentException("MODE MODEL_ROOT pages.jsonl COUNT THREADS");
string mode = args[0], models = Path.GetFullPath(args[1]), manifest = Path.GetFullPath(args[2]);
int count = int.Parse(args[3]), threads = int.Parse(args[4]);
if (count < 1 || threads is not (1 or 2 or 4)) throw new ArgumentOutOfRangeException(nameof(args));
var pages = File.ReadLines(manifest).Select(line => JsonSerializer.Deserialize<Page>(line)!)
    .Where(p => p.split == "test").Take(count).ToArray();
if (pages.Length != count || pages.Select(p => p.id).Distinct().Count() != count)
    throw new InvalidDataException("Missing or duplicated samples.");
byte[] Read(Page p)
{
    var file = File.ReadAllBytes(Path.Combine(Path.GetDirectoryName(manifest)!, p.path));
    if (!Convert.ToHexString(SHA256.HashData(file)).Equals(p.sha256, StringComparison.OrdinalIgnoreCase))
        throw new InvalidDataException(p.id);
    return file;
}

using var process = Process.GetCurrentProcess();
var load = Stopwatch.StartNew();
using var indra = mode is "indra" or "indra-det" ? IndraRuntime.Load(Path.Combine(models,"indra-ocr")) : null;
using var pleias = mode == "pleias" ? PleiasRuntime.Load(Path.Combine(models,"pleias-ocr"), new()
{
    Threads = threads, PythonExecutable = Environment.GetEnvironmentVariable("PLEIAS_PYTHON") ?? "python"
}) : null;
if (indra == null && pleias == null && mode is not ("tiny" or "small")) throw new ArgumentException(mode);
int workers = indra == null && pleias == null ? threads : 1;
var detectors = new PpOcrV6Detector?[workers];
try
{
    if (indra == null && pleias == null)
        for (int i = 0; i < workers; i++)
            detectors[i] = PpOcrV6Runtime.LoadDetector(Path.Combine(models, $"pp-ocrv6-{mode}-det-onnx", "inference.onnx"));
    load.Stop();

    (object Output, double? WorkerMs) Run(OcrImage page, int worker)
    {
        if (indra != null)
            return mode == "indra-det" ? (indra.Detect(page.AsView()), null) : (indra.RecognizePage(page.AsView()), null);
        if (pleias != null)
        {
            var result = pleias.Recognize(page.AsView());
            return (result.Markdown, result.Latency.TotalMilliseconds);
        }
        var detector = detectors[worker]!;
        return (workers == 1 ? detector.Detect(page.AsView()) : detector.DetectSingleThread(page.AsView()), null);
    }

    var warm = OcrImage.Load(Read(pages[0]));
    var first = Stopwatch.StartNew();
    for (int i = 0; i < workers; i++) Run(warm, i);
    first.Stop();
    var samples = new Sample[count];
    // Keep only a bounded group of images resident. Decode and verification are outside the inference window.
    double elapsed = 0, cpu = 0;
    long allocated = 0;
    for (int start = 0; start < count; start += 16)
    {
        int size = Math.Min(16, count - start);
        var images = new OcrImage[size];
        var decode = new double[size];
        var outputs = new object[size];
        for (int i = 0; i < size; i++)
        {
            var data = Read(pages[start+i]);
            var tick = Stopwatch.GetTimestamp();
            images[i] = OcrImage.Load(data);
            decode[i] = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
        }
        var before = process.TotalProcessorTime;
        long bytes = GC.GetTotalAllocatedBytes(true);
        var clock = Stopwatch.StartNew();
        Parallel.For(0, workers, worker =>
        {
            for (int i = worker; i < size; i += workers)
            {
                var tick = Stopwatch.GetTimestamp();
                var (result, workerMs) = Run(images[i], worker);
                double ms = Stopwatch.GetElapsedTime(tick).TotalMilliseconds;
                outputs[i] = result;
                samples[start+i] = new(pages[start+i].id, decode[i], ms, workerMs, "");
            }
        });
        elapsed += clock.Elapsed.TotalMilliseconds;
        allocated += GC.GetTotalAllocatedBytes(true) - bytes;
        cpu += (process.TotalProcessorTime-before).TotalMilliseconds;
        for (int i = 0; i < size; i++)
        {
            string hash = Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(outputs[i])));
            samples[start+i] = samples[start+i] with { hash = hash };
        }
    }
    process.Refresh();
    Console.WriteLine(JsonSerializer.Serialize(new {
        mode, workers, threads, count, loadMs = load.Elapsed.TotalMilliseconds, warmupMs = first.Elapsed.TotalMilliseconds,
        elapsed, rate = 1000 * count / elapsed, cpu, allocated, peak = process.PeakWorkingSet64, samples
    }));
}
finally
{
    foreach (var detector in detectors) detector?.Dispose();
}

record Page(string id, string path, string split, string sha256);
record Sample(string id, double decodeMs, double ms, double? workerMs, string hash);
