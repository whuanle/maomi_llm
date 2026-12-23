using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

if (args.Length is not (3 or 5) || (args.Length == 5 && args[3] != "--review-port"))
    throw new ArgumentException("Hybrid.dll MODEL MANIFEST OUTPUT [--review-port PORT]");

var options = new JsonSerializerOptions(JsonSerializerDefaults.Web);
string root = Path.GetDirectoryName(Path.GetFullPath(args[1]))!;
string output = args[2];
Directory.CreateDirectory(output);
if (new[] { "warm.jsonl", "rows.jsonl", "runtime.json" }.Any(f => File.Exists(Path.Combine(output, f))))
    throw new IOException("Expected a fresh output directory");
using var cancellation = new CancellationTokenSource();
Console.CancelKeyPress += (_, e) => { e.Cancel = true; cancellation.Cancel(); };
var ct = cancellation.Token;
var warm = new List<Input>();
var test = new List<Input>();
var ids = new HashSet<string>();
var hashes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
foreach (var line in File.ReadLines(args[1]))
{
    var item = JsonSerializer.Deserialize<Sample>(line, options) ?? throw new InvalidDataException();
    var png = File.ReadAllBytes(Path.GetFullPath(item.Path, root));
    if (png.Length < 8 || !png.AsSpan(0, 8).SequenceEqual(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }) ||
        !string.Equals(item.Sha256, Convert.ToHexString(SHA256.HashData(png)), StringComparison.OrdinalIgnoreCase) ||
        !ids.Add(item.Id) || !hashes.Add(item.Sha256) || item.Split is not ("warm" or "test"))
        throw new InvalidDataException($"Invalid or duplicate input: {item.Id}");
    (item.Split == "warm" ? warm : test).Add(new Input(item.Id, item.Sha256, png));
}
if (warm.Count == 0 || test.Count == 0) throw new InvalidDataException("Empty split");
using var process = Process.GetCurrentProcess();
ulong mask = OperatingSystem.IsWindows() ? (ulong)process.ProcessorAffinity : 0;
var clock = Stopwatch.StartNew();
using var session = PpOcrV4Fp32Runtime.Load(args[0], ct);
using var reviewer = args.Length == 5 ? new LoopbackReviewer(int.Parse(args[4])) : null;
double loadMs = clock.Elapsed.TotalMilliseconds;
var warmRows = new List<Row>(warm.Count);
foreach (var item in warm)
{
    // Prime the optional service even if every warm-up line is high-confidence.
    warmRows.Add(await Recognize(item, force: warmRows.Count == 0));
}
var rows = new List<Row>(test.Count);
var before = process.TotalProcessorTime;
clock.Restart();
foreach (var item in test) rows.Add(await Recognize(item, force: false));
clock.Stop();
var cpu = process.TotalProcessorTime - before;
ct.ThrowIfCancellationRequested();
process.Refresh();
var runtime = new
{
    mask, loadMs, wallMs = clock.Elapsed.TotalMilliseconds, cpuMs = cpu.TotalMilliseconds,
    peakBytes = process.PeakWorkingSet64, threshold = LoopbackReviewer.Threshold,
    enabled = reviewer != null, runtime = Environment.Version.ToString()
};
File.WriteAllLines(Path.Combine(output, "warm.jsonl"), warmRows.Select(r => JsonSerializer.Serialize(r, options)));
File.WriteAllLines(Path.Combine(output, "rows.jsonl"), rows.Select(r => JsonSerializer.Serialize(r, options)));
File.WriteAllText(Path.Combine(output, "runtime.json"), JsonSerializer.Serialize(runtime, options));

async Task<Row> Recognize(Input item, bool force)
{
    ct.ThrowIfCancellationRequested();
    long start = Stopwatch.GetTimestamp();
    var image = OcrImage.Load(item.Png, ct);
    var result = session.Run(LineFit.Prepare(image), ct);
    float confidence = result.MeanConfidence;
    if (!float.IsFinite(confidence)) throw new InvalidDataException("Nonfinite CTC confidence");
    long afterCtc = Stopwatch.GetTimestamp();
    Review? review = null;
    if (reviewer != null && (force || confidence < LoopbackReviewer.Threshold))
        review = await reviewer.RunAsync(item.Png, ct);
    ct.ThrowIfCancellationRequested();
    string text = review is { Error: null, Candidate: not null } ? review.Candidate : result.Text;
    long end = Stopwatch.GetTimestamp();
    return new Row(item.Id, item.Sha256, result.Text, confidence, review, text,
        Stopwatch.GetElapsedTime(start, afterCtc).TotalMilliseconds,
        review == null ? 0 : Stopwatch.GetElapsedTime(afterCtc, end).TotalMilliseconds,
        Stopwatch.GetElapsedTime(start, end).TotalMilliseconds);
}

internal sealed record Sample(string Id, string Split, string Path, string Sha256);
internal sealed record Input(string Id, string Sha256, byte[] Png);
internal sealed record Row(string Id, string Sha256, string Baseline, float Confidence, Review? Review,
    string Text, double CtcMs, double ReviewMs, double Ms);
