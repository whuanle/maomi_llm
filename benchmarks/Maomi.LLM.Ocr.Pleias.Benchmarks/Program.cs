using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.Pleias;

if (args.Length < 6)
    throw new ArgumentException("Expected --manifest PATH --module-path PATH --image PATH [--threads N] [--warmup N] [--iterations N] [--json PATH]");

var options = Parse(args);
string manifest = Path.GetFullPath(options["--manifest"]);
string modulePath = Path.GetFullPath(options["--module-path"]);
string imagePath = Path.GetFullPath(options["--image"]);
string python = options.TryGetValue("--python", out string? pythonPath) ? Path.GetFullPath(pythonPath) : "python";
int threads = ReadInt(options, "--threads", 4, 1, 64);
int warmup = ReadInt(options, "--warmup", 1, 0, 100);
int iterations = ReadInt(options, "--iterations", 5, 1, 1000);

byte[] imageBytes = File.ReadAllBytes(imagePath);
OcrImage image = OcrImage.Load(imageBytes);
Process process = Process.GetCurrentProcess();
var startup = Stopwatch.StartNew();
using var reader = PleiasRuntime.Load(manifest, new()
{
    PythonExecutable = python,
    PythonModulePath = modulePath,
    Threads = threads,
    StartupTimeout = TimeSpan.FromMinutes(2),
    RequestTimeout = TimeSpan.FromMinutes(5),
});
startup.Stop();

var first = Stopwatch.StartNew();
PleiasOcrResult firstResult = reader.Recognize(image.AsView());
first.Stop();

for (int index = 0; index < warmup; index++)
    _ = reader.Recognize(image.AsView());

var endToEnd = new double[iterations];
var runtime = new double[iterations];
var predictions = new string[iterations];
for (int index = 0; index < iterations; index++)
{
    var timer = Stopwatch.StartNew();
    PleiasOcrResult result = reader.Recognize(image.AsView());
    timer.Stop();
    endToEnd[index] = timer.Elapsed.TotalMilliseconds;
    runtime[index] = result.Latency.TotalMilliseconds;
    predictions[index] = result.Markdown;
}

string markdown = predictions[0];
var report = new BenchmarkReport(firstResult.Model, reader.BundleName, reader.RuntimeVersion, manifest,
    Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(manifest))), imagePath,
    Convert.ToHexStringLower(SHA256.HashData(imageBytes)), image.Width, image.Height, threads, warmup,
    iterations, new(Environment.Version.ToString(), Environment.OSVersion.VersionString,
        System.Runtime.InteropServices.RuntimeInformation.OSArchitecture.ToString(), Environment.ProcessorCount),
    startup.Elapsed.TotalMilliseconds, new(first.Elapsed.TotalMilliseconds, firstResult.Latency.TotalMilliseconds),
    new(Summary(endToEnd), Summary(runtime), predictions.All(value => value == markdown)),
    new(process.WorkingSet64 / 1048576.0, process.PeakWorkingSet64 / 1048576.0,
        process.TotalProcessorTime.TotalMilliseconds), markdown, firstResult.Document);

string json = JsonSerializer.Serialize(report, BenchmarkJsonContext.Default.BenchmarkReport);
if (options.TryGetValue("--json", out string? jsonPath))
{
    Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(jsonPath))!);
    File.WriteAllText(jsonPath, json + Environment.NewLine);
}
else Console.WriteLine(json);

static Dictionary<string, string> Parse(string[] arguments)
{
    var result = new Dictionary<string, string>(StringComparer.Ordinal);
    var switches = new HashSet<string>(["--manifest", "--module-path", "--image", "--python", "--threads", "--warmup", "--iterations", "--json"]);
    for (int index = 0; index < arguments.Length; index += 2)
    {
        if (index + 1 >= arguments.Length || !switches.Contains(arguments[index]) || !result.TryAdd(arguments[index], arguments[index + 1]))
            throw new ArgumentException("Invalid or duplicate benchmark argument.");
    }
    foreach (string required in new[] { "--manifest", "--module-path", "--image" })
        if (!result.ContainsKey(required)) throw new ArgumentException($"Missing {required}.");
    return result;
}

static int ReadInt(Dictionary<string, string> options, string name, int fallback, int min, int max)
{
    int value = options.TryGetValue(name, out string? text) ? int.Parse(text) : fallback;
    if (value < min || value > max) throw new ArgumentOutOfRangeException(name);
    return value;
}

static BenchmarkSummary Summary(double[] values)
{
    double[] sorted = values.Order().ToArray();
    return new(values, sorted[0], Percentile(sorted, 0.5), Percentile(sorted, 0.95),
        sorted[^1], values.Average());
}

static double Percentile(double[] sorted, double percentile) =>
    sorted[(int)Math.Ceiling(percentile * sorted.Length) - 1];

internal sealed record BenchmarkReport(string Model, string Bundle, string Runtime, string Manifest,
    string ManifestSha256, string Image, string ImageSha256, int ImageWidth, int ImageHeight, int Threads,
    int Warmup, int Iterations, BenchmarkEnvironment Environment, double StartupMs, BenchmarkFirst First,
    BenchmarkHot Hot, BenchmarkProcess Process, string Markdown, JsonElement Document);
internal sealed record BenchmarkEnvironment(string Dotnet, string Os, string Architecture, int LogicalProcessors);
internal sealed record BenchmarkFirst(double EndToEndMs, double RuntimeMs);
internal sealed record BenchmarkHot(BenchmarkSummary EndToEnd, BenchmarkSummary Runtime, bool Stable);
internal sealed record BenchmarkProcess(double WorkingSetMiB, double PeakWorkingSetMiB, double TotalProcessorMs);
internal sealed record BenchmarkSummary(double[] Samples, double MinMs, double P50Ms, double P95Ms,
    double MaxMs, double MeanMs);

[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    GenerationMode = JsonSourceGenerationMode.Serialization)]
[JsonSerializable(typeof(BenchmarkReport))]
internal partial class BenchmarkJsonContext : JsonSerializerContext;
