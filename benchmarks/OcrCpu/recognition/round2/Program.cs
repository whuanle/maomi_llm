using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
using Maomi.LLM.Runtime.Onnx;

if (args.Length < 5) throw new ArgumentException("models corpus id sessions mode [affinity]");
string models = args[0], corpus = args[1], id = args[2], mode = args[4];
int concurrency = int.Parse(args[3]);
using var process = Process.GetCurrentProcess();
if (args.Length > 5 && OperatingSystem.IsWindows()) process.ProcessorAffinity = (nint)Convert.ToInt64(args[5], 16);
using var catalog = JsonDocument.Parse(File.ReadAllBytes("src/Maomi.LLM.Models/catalog.json"));
var entry = catalog.RootElement.EnumerateArray().Single(x => x.GetProperty("id").GetString() == id);
string file = entry.GetProperty("entry").GetString()!;
string path = Path.Combine(models, id, file);
var hash = entry.GetProperty("files").EnumerateArray().Single(x => x.GetProperty("path").GetString() == file).GetProperty("sha256").GetString();
using (var stream = File.OpenRead(path))
    if (!Convert.ToHexString(SHA256.HashData(stream)).Equals(hash, StringComparison.OrdinalIgnoreCase))
        throw new InvalidDataException(path);
var rows = File.ReadLines(Path.Combine(corpus, "rows.tsv")).Select(line =>
{
    var f = line.Split('\t');
    var rgb = File.ReadAllBytes(Path.Combine(corpus, f[0] + ".rgb"));
    if (!Convert.ToHexString(SHA256.HashData(rgb)).Equals(f[4], StringComparison.OrdinalIgnoreCase))
        throw new InvalidDataException(f[0]);
    return new Sample(f[0], rgb, int.Parse(f[1]), int.Parse(f[2]), f[3]);
}).ToArray();
if (rows.Length != 176 || rows.Sum(x => x.Expected.Length) != 1035) throw new InvalidDataException("Corpus mismatch");
IOcrRecognitionSession Load() => id switch
{
    "pp-ocrv6-tiny-rec" or "pp-ocrv5-mobile-rec-onnx" => new OnnxLine(path, id),
    "pp-ocrv5-mobile-rec-safetensors" => PpOcrV5Runtime.Load(path),
    _ => PpOcrV6Runtime.Load(path)
};
var sessions = Enumerable.Range(0, concurrency).Select(_ => Load()).ToArray();
try
{
    foreach (var session in sessions)
        foreach (var row in rows[^10..]) session.Run(row.View);
    if (mode == "pages")
    {
        using var detector = PpOcrV6Runtime.LoadDetector(Path.Combine(models, "pp-ocrv6-tiny-det-onnx/inference.onnx"));
        foreach (var name in new[] { "agenda", "order", "page-0", "page-1" })
        {
            var image = OcrImage.Load(Path.Combine(models, "..", name + ".png"));
            for (int repeat = -1; repeat < 1; repeat++)
            {
                var start = Stopwatch.GetTimestamp();
                var boxes = detector.Detect(image.AsView());
                var det = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                var lines = new List<object>();
                foreach (var b in boxes)
                {
                    int h = Math.Max(b.Height, (b.Width * 48 + 319) / 320);
                    int y = Math.Clamp(b.Y - (h - b.Height) / 2, 0, image.Height - h);
                    var line = sessions[0].Run(image.Crop(b.X, y, b.Width, h).AsView());
                    lines.Add(new { b.X, b.Y, b.Width, b.Height, line });
                }
                var ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                if (repeat >= 0) Console.WriteLine(JsonSerializer.Serialize(new { name, det, ms, lines }));
            }
        }
        return;
    }
    if (mode == "check")
    {
        var first = rows[0];
        var rec = sessions[0];
        var original = JsonSerializer.Serialize(rec.Run(first.View));
        try { rec.Run(first.View, new CancellationToken(true)); throw new InvalidOperationException("Ignored cancellation"); }
        catch (OperationCanceledException) { }
        if (JsonSerializer.Serialize(rec.Run(first.View)) != original) throw new InvalidOperationException("Reuse");
        var wide = new Sample("wide", new byte[3 * 640 * 48], 640, 48, "");
        bool svtr = id.Contains("-small-") || id.Contains("-medium-");
        try
        {
            var result = rec.Run(wide.View);
            if (!svtr) throw new InvalidOperationException("Unexpected wide input");
            Console.WriteLine(JsonSerializer.Serialize(new { wide.Name, result }));
        }
        catch (EngineException e) when (!svtr && e.Code == EngineError.InputLimitExceeded) { }
        rows = [new("short", new byte[3 * 48], 1, 48, ""), new("blank", new byte[3 * 320 * 48], 320, 48, ""),
            first, rows[2], first];
    }
    if (mode == "profile") rows = rows[..20];
    if (mode == "steady") rows = Enumerable.Repeat(rows, 10).SelectMany(batch => batch).ToArray();
    var outputs = new OcrRecResult[rows.Length];
    var times = new double[rows.Length];
    using var gate = new Barrier(concurrency + 1);
    var tasks = sessions.Select((session, worker) => Task.Factory.StartNew(() =>
    {
        gate.SignalAndWait();
        for (int i = worker; i < rows.Length; i += concurrency)
        {
            long t = Stopwatch.GetTimestamp();
            outputs[i] = session.Run(rows[i].View);
            times[i] = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
        }
    }, TaskCreationOptions.LongRunning)).ToArray();
    while (gate.ParticipantsRemaining > 1) Thread.Yield();
    var cpu = process.TotalProcessorTime;
    var alloc = GC.GetTotalAllocatedBytes(true);
    long t0 = Stopwatch.GetTimestamp();
    gate.SignalAndWait();
    Task.WaitAll(tasks);
    var elapsed = Stopwatch.GetElapsedTime(t0).TotalMilliseconds;
    var allocated = GC.GetTotalAllocatedBytes(true) - alloc;
    process.Refresh();
    var cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
    var peak = process.PeakWorkingSet64;
    Console.WriteLine(JsonSerializer.Serialize(new { id, concurrency, elapsed, cpuMs, peak, allocated, times,
        rows = rows.Select((x, i) => new { x.Name, x.Expected, result = outputs[i] }) }));
}
finally { foreach (var session in sessions) session.Dispose(); }

record Sample(string Name, byte[] Pixels, int W, int H, string Expected)
{
    public ImageView View => new(Pixels, W, H, W * 3, ImagePixelFormat.Rgb24);
}

sealed class OnnxLine : IOcrRecognitionSession
{
    private readonly ModelLoader _loader = new(new() { MaxSessions = 1, MaxCpuConcurrency = 1, CpuKernels = new() { AllowFp32Accumulation = true } });
    private readonly OnnxModel _model;
    private readonly OnnxTop1Session _session;
    private readonly string[] _labels;
    private readonly byte[] _scratch = new byte[3 * 48 * 320];
    private readonly float[] _input = new float[3 * 48 * 320], _scores = new float[40];
    private readonly int[] _ids = new int[40];

    internal OnnxLine(string path, string id)
    {
        _model = _loader.LoadOnnx(path, [1, 3, 48, 320]);
        _session = _model.CreateTop1Session();
        _labels = id == "pp-ocrv6-tiny-rec"
            ? ["", .. File.ReadAllLines(Path.Combine(Path.GetDirectoryName(path)!, "ppocr_keys.txt")), " "]
            : JsonSerializer.Deserialize<string[]>(File.ReadAllText("src/Maomi.LLM.Runtime.Ocr.PpOcrV5/characters.json"))!;
    }

    public OcrRecResult Run(in ImageView image, CancellationToken cancellationToken = default)
    {
        PaddleCtcPreprocessor.Prepare48x320(image, _scratch, _input, cancellationToken);
        _session.Run(_input, _ids, _scores, cancellationToken, skipZeroClassScore: true);
        return CtcDecoder.DecodeTop1(_ids, _scores, _labels, cancellationToken);
    }

    public void Dispose()
    {
        _session.Dispose();
        _model.Dispose();
        _loader.CpuScheduler.Dispose();
    }
}
