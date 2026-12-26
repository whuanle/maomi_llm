using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Marian;

if (args.Length != 3 && !(args.Length == 4 && args[3] == "pool"))
    throw new ArgumentException("weights data output [pool]");
bool sharedPool = args.Length == 4;
using var process = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) process.ProcessorAffinity = 85;
else throw new PlatformNotSupportedException();
var json = new JsonSerializerOptions(JsonSerializerDefaults.Web);
IEnumerable<T> Read<T>(string name) => File.ReadLines(Path.Combine(args[1], $"{name}.en-zh.jsonl"))
    .Select(line => JsonSerializer.Deserialize<T>(line, json)!);
var lookup = Read<Segment>("segments").ToDictionary(row => row.Id);
var loader = new ModelLoader(new() { MaxControlledBytes = 1L << 30, MaxCpuConcurrency = 4 },
    adapters: new ModelAdapterRegistry(MarianTranslationRuntime.BatchedAdapter));
using var cpu = loader.CpuScheduler;
using var model = loader.Load(args[0]);
await using var runtime = model.CreateInferenceRuntime(new()
{
    WorkerCount = sharedPool ? 4 : 8, MaxSessions = 8, StreamBufferCapacity = 161,
    UseDedicatedWorkers = sharedPool
});
var sessions = Enumerable.Range(0, 8).Select(_ =>
    runtime.CreateMarianTranslationSession(model, new() { MaxProjectionThreads = 1 })).ToArray();
var options = new InferenceSubmissionOptions { Streaming = true, Timeout = TimeSpan.FromMinutes(2) };
var results = new List<object>();
try
{
    await Translate(Read<Segment>("warmup").Take(10).ToArray());
    foreach (var document in Read<Document>("long"))
    {
        var clock = Stopwatch.StartNew();
        int cursor = 0;
        var work = new List<Segment>();
        foreach (string id in document.Segments)
        {
            var segment = lookup[id];
            while (cursor < document.Text.Length && char.IsWhiteSpace(document.Text[cursor])) cursor++;
            string text = document.Text.Substring(cursor, segment.Text.Length);
            if (text != segment.Text || segment.Document != document.DocumentId ||
                (work.Count > 0 && (segment.Paragraph, segment.Sentence).CompareTo(
                    (work[^1].Paragraph, work[^1].Sentence)) <= 0))
                throw new InvalidDataException(id);
            work.Add(segment with { Text = text });
            cursor += text.Length;
        }
        if (cursor != document.Text.Length || work.Count != document.Segments.Distinct().Count())
            throw new InvalidDataException(document.Id);
        var rows = await Translate(work);
        var output = new StringBuilder();
        for (int i = 0; i < rows.Length; i++)
        {
            if (i > 0 && work[i - 1].Paragraph != work[i].Paragraph) output.Append("\n\n");
            output.Append(rows[i].Result.Text);
        }
        string textResult = output.ToString();
        clock.Stop();
        results.Add(new { document.Id, ms = clock.Elapsed.TotalMilliseconds, output = textResult, rows });
    }
}
finally
{
    foreach (var session in sessions) await session.DisposeAsync();
}
File.WriteAllText(args[2], JsonSerializer.Serialize(results, json));

async Task<Row[]> Translate(IReadOnlyList<Segment> work)
{
    var rows = new Row[work.Count];
    int next = -1;
    await Task.WhenAll(sessions.Select(async session =>
    {
        while (true)
        {
            int i = Interlocked.Increment(ref next);
            if (i >= work.Count) return;
            var segment = work[i];
            var tokens = new List<int>();
            var times = new List<double>();
            var clock = Stopwatch.StartNew();
            var task = session.Submit(segment.Text, options);
            await foreach (var item in task.Events)
            {
                if (item.IsTerminal) continue;
                times.Add(clock.Elapsed.TotalMilliseconds);
                tokens.Add(int.Parse(item.Delta!));
            }
            var done = await task.Completion;
            double displayMs = clock.Elapsed.TotalMilliseconds;
            if (done.Status != InferenceTaskStatus.Completed || done.Output is not { } result ||
                result.SourceTokenCount > 512 || !tokens.SequenceEqual(result.GeneratedTokenIds))
                throw new InvalidDataException(segment.Id);
            rows[i] = new(segment.Id, segment.Paragraph, segment.Sentence, times, displayMs, result);
        }
    }));
    return rows;
}

record Segment(string Id, string Document, int Paragraph, int Sentence, string Text);
record Document(string Id, [property: JsonPropertyName("document")] string DocumentId, string Text, string[] Segments);
record Row(string Id, int Paragraph, int Sentence, List<double> Times, double DisplayMs, MarianTranslationResult Result);
