using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

if (args is ["test"])
{
    RotationTests.Run();
    return;
}
if (args.Length != 4 || args[0] is not ("normal" or "rotate"))
    throw new ArgumentException("normal|rotate manifest.jsonl model.gguf outputDir");
using var process = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows()) process.ProcessorAffinity = (nint)(1 << 2);
var (mode, manifest, model, output) = (args[0], Path.GetFullPath(args[1]), args[2], args[3]);
bool rotate = mode == "rotate";
Directory.CreateDirectory(output);
string rows = Path.Combine(output, "rows.jsonl");
string summary = Path.Combine(output, "summary.json");
if (File.Exists(rows) || File.Exists(summary)) throw new IOException("Use a new output directory");
var inputs = new List<(string Id, bool Warm, OcrImage Crop)>();
var ids = new HashSet<string>();
var warmHashes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
var testHashes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
foreach (string line in File.ReadLines(manifest))
{
    using var doc = JsonDocument.Parse(line);
    var item = doc.RootElement;
    var split = item.GetProperty("split").GetString();
    if (split is not ("test" or "warm")) continue;
    string id = item.GetProperty("id").GetString()!;
    if (!ids.Add(id)) throw new InvalidDataException("Duplicate " + id);
    string path = Path.Combine(Path.GetDirectoryName(manifest)!, item.GetProperty("path").GetString()!);
    byte[] bytes = File.ReadAllBytes(path);
    string digest = Convert.ToHexString(SHA256.HashData(bytes));
    if (!string.Equals(digest, item.GetProperty("sha256").GetString(), StringComparison.OrdinalIgnoreCase))
        throw new InvalidDataException(id);
    (split == "warm" ? warmHashes : testHashes).Add(digest);
    inputs.Add((id, split == "warm", OcrImage.Load(bytes)));
}
if (warmHashes.Count == 0 || testHashes.Count == 0 || warmHashes.Overlaps(testHashes))
    throw new InvalidDataException("Expected independent warm and test inputs");
var load = Stopwatch.StartNew();
using var session = new CountingSession(PpOcrV4Fp32Runtime.Load(model));
double loadMs = load.Elapsed.TotalMilliseconds;
OcrRecResult Recognize(OcrImage crop) => rotate
    ? session.RecognizeWithRotation48x320(crop)
    : session.Run(LineFit.Prepare(crop));
foreach (var item in inputs)
    if (item.Warm) Recognize(item.Crop);

var cases = inputs.Where(x => !x.Warm).ToArray();
var records = new Row[cases.Length];
var cpu = process.TotalProcessorTime;
long allocated = GC.GetAllocatedBytesForCurrentThread();
long start = Stopwatch.GetTimestamp();
for (int i = 0; i < cases.Length; i++)
{
    var sample = cases[i];
    int calls = session.Calls;
    long t = Stopwatch.GetTimestamp();
    var result = Recognize(sample.Crop);
    double ms = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
    records[i] = new Row(sample.Id, result.Text, result.MeanConfidence, session.Calls - calls, ms);
}
double elapsed = Stopwatch.GetElapsedTime(start).TotalSeconds;
allocated = GC.GetAllocatedBytesForCurrentThread() - allocated;
double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
int count = records.Length;
var times = records.Select(x => x.Ms).Order().ToArray();
var format = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
var stats = new
{
    mode, loadMs, count, success = count, calls = records.Sum(x => x.Calls), seconds = elapsed,
    rate = count / elapsed, cpuMs, allocated, peak = process.PeakWorkingSet64,
    p50 = (times[(count - 1) / 2] + times[count / 2]) / 2,
    p95 = times[(int)Math.Ceiling(.95 * count) - 1], p99 = times[(int)Math.Ceiling(.99 * count) - 1],
    manifestSha256 = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(manifest))),
    modelSha256 = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(model)))
};
File.WriteAllLines(rows, records.Select(x => JsonSerializer.Serialize(x, format)));
string json = JsonSerializer.Serialize(stats, format);
File.WriteAllText(summary, json);
Console.WriteLine(json);

internal sealed record Row(string Id, string Text, float Confidence, int Calls, double Ms);
internal sealed class CountingSession(IOcrRecognitionSession source) : IOcrRecognitionSession
{
    public int Calls { get; private set; }
    public OcrRecResult Run(in ImageView image, CancellationToken cancellationToken = default)
    {
        Calls++;
        return source.Run(in image, cancellationToken);
    }
    public void Dispose() => source.Dispose();
}
