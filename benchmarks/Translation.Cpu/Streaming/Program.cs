using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using Maomi.LLM.Runtime.Models.Translation.Marian;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

if (args.Length != 5) throw new ArgumentException("family weights data output affinity");
using var process = Process.GetCurrentProcess();
if (OperatingSystem.IsLinux() || OperatingSystem.IsWindows()) process.ProcessorAffinity = int.Parse(args[4]);
string family = args[0];
ModelAdapter adapter = family switch
{
    "marian" => MarianTranslationRuntime.Adapter,
    "small100" or "m2m100" => M2M100TranslationRuntime.Adapter,
    "plamo" => PlamoTranslationRuntime.Adapter,
    "hunyuan" => HunyuanTranslationRuntime.Adapter,
    "index" => IndexTranslateRuntime.Adapter,
    _ => throw new ArgumentException(family)
};
var loader = new ModelLoader(new() { MaxControlledBytes = 8L << 30, MaxCpuConcurrency = 4 }, adapters: new(adapter));
using var cpu = loader.CpuScheduler;
using var model = loader.Load(args[1]);
await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxOperationStateBytes = 112L << 20 });
await using IAsyncDisposable session = family switch
{
    "marian" => runtime.CreateMarianTranslationSession(model),
    "small100" or "m2m100" => runtime.CreateM2M100TranslationSession(model),
    "plamo" => runtime.CreatePlamoTranslationSession(model),
    "hunyuan" => runtime.CreateHunyuanTranslationSession(model),
    "index" => runtime.CreateIndexTranslateTranslationSession(model),
    _ => throw new ArgumentException(family)
};
var records = new List<object>();
var options = new InferenceSubmissionOptions { Streaming = true, Timeout = TimeSpan.FromMinutes(2) };
foreach (var split in new[] { "warmup", "business", "dev" })
{
    var inputs = File.ReadLines(Path.Combine(args[2], $"{split}.en-zh.jsonl")).Take(split == "warmup" ? 1 : 4);
    foreach (var line in inputs)
    {
        var row = JsonDocument.Parse(line).RootElement;
        var text = row.GetProperty("text").GetString()!;
        var id = row.GetProperty("id").GetString()!;
        int delay = split == "business" && id.Contains(".04.") ? 50 : 0;
        var clock = Stopwatch.StartNew();
        switch (session)
        {
            case MarianTranslationInferenceSession m:
                await Observe(m.Submit(text, options), r => (r.Text, r.GeneratedTokenIds));
                break;
            case M2M100TranslationInferenceSession m:
                await Observe(m.Submit(new(text, "en", "zh"), options), r => (r.Text, r.GeneratedTokenIds));
                break;
            case PlamoTranslationInferenceSession p:
                await Observe(p.Submit(new(text, "en", "zh-hans"), options), r => (r.Text, r.GeneratedTokenIds));
                break;
            case HunyuanTranslationInferenceSession h:
                await Observe(h.Submit(new(text, "en", "zh"), options), r => (r.Text, r.GeneratedTokenIds));
                break;
            case IndexTranslateTranslationInferenceSession x:
                await Observe(x.Submit(new(text, "en", "zh"), options), r => (r.Text, r.GeneratedTokenIds));
                break;
        }

        async Task Observe<T>(InferenceTask<T> job, Func<T, (string Text, IReadOnlyList<int> Ids)> read)
        {
            var tokens = new List<int>();
            var times = new List<double>();
            int progress = 0;
            await foreach (var evt in job.Events)
            {
                if (evt.IsTerminal) continue;
                if (!int.TryParse(evt.Delta, out int token)) { progress++; continue; }
                times.Add(clock.Elapsed.TotalMilliseconds);
                tokens.Add(token);
                if (delay > 0) await Task.Delay(delay);
            }
            var done = await job.Completion;
            double displayMs = clock.Elapsed.TotalMilliseconds;
            if (done.Status != InferenceTaskStatus.Completed || done.Output is null)
                throw new InvalidOperationException($"{done.Status} {done.Error}");
            var output = read(done.Output);
            records.Add(new { family, split, id, delay, progress, times, tokens, displayMs,
                output.Text, output.Ids, exact = tokens.SequenceEqual(output.Ids) });
        }
    }
}
File.WriteAllText(args[3], JsonSerializer.Serialize(records, new JsonSerializerOptions(JsonSerializerDefaults.Web)));
