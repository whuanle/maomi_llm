using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using Maomi.LLM.Runtime.Models.Translation.Marian;

if (args.Length != 5) throw new ArgumentException("family weights warmup.jsonl input.jsonl output.json");
var json = new JsonSerializerOptions(JsonSerializerDefaults.Web);
Sample[] Read(string path) => File.ReadLines(path).Select(line => JsonSerializer.Deserialize<Sample>(line, json)!).ToArray();
var warmup = Read(args[2]).Take(4).ToArray();
var samples = Read(args[3]);
using var process = Process.GetCurrentProcess();
var startupCpu = process.TotalProcessorTime;
var start = Stopwatch.GetTimestamp();
if (args[0] == "marian")
{
    using var translator = MarianTranslationRuntime.Load(args[1]);
    Measure(row => translator.Translate(row.Text));
}
else
{
    using var translator = M2M100TranslationRuntime.Load(args[1]);
    Measure(row => translator.Translate(row.Text, row.Source, row.Target));
}

void Measure(Func<Sample, string> translate)
{
    double loadMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    process.Refresh();
    long loaded = process.WorkingSet64;
    var firstStart = Stopwatch.GetTimestamp();
    var first = translate(warmup[0]);
    double firstMs = Stopwatch.GetElapsedTime(firstStart).TotalMilliseconds;
    process.Refresh();
    double startupCpuMs = (process.TotalProcessorTime - startupCpu).TotalMilliseconds;
    long firstPeak = process.PeakWorkingSet64;
    foreach (var row in warmup.Skip(1)) translate(row);

    var results = new Result[samples.Length];
    process.Refresh();
    var cpu = process.TotalProcessorTime;
    long allocated = GC.GetTotalAllocatedBytes(true);
    var begin = Stopwatch.GetTimestamp();
    for (int i = 0; i < samples.Length; i++)
    {
        var row = samples[i];
        var before = Stopwatch.GetTimestamp();
        string text = translate(row);
        results[i] = new(row.Id, text, Stopwatch.GetElapsedTime(before).TotalMilliseconds);
    }
    double seconds = Stopwatch.GetElapsedTime(begin).TotalSeconds;
    allocated = GC.GetTotalAllocatedBytes(true) - allocated;
    process.Refresh();
    double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
    var summary = new
    {
        loadMs, loaded, firstMs, first, startupCpuMs, firstPeak, seconds, cpuMs, allocated,
        rss = process.WorkingSet64, peak = process.PeakWorkingSet64,
        rate = samples.Length / seconds, workers = Environment.ProcessorCount
    };
    File.WriteAllText(args[4], JsonSerializer.Serialize(new { summary, results }, json));
    Console.WriteLine($"{args[0]} {summary.rate:F3} req/s, CPU {cpuMs / samples.Length:F1} ms/req, peak {summary.peak >> 20} MiB");
}

record Sample(string Id, string Source, string Target, string Text);
record Result(string Id, string Text, double Ms);
