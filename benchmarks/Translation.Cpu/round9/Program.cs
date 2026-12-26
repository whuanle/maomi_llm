using System.Diagnostics;
using System.Text.Json;
using System.Threading.Channels;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

if (args.Length != 2) throw new ArgumentException("weights output.json (run from the repo root)");
const string root = "benchmarks/Translation.Cpu";
var json = new JsonSerializerOptions(JsonSerializerDefaults.Web);
var reference = JsonSerializer.Deserialize<Report>(File.ReadAllBytes($"{root}/round8/results/20261227.compact.json"), json)!;
Sample[] Read(string split) => File.ReadLines($"{root}/reference/data/{split}.en-zh.jsonl")
    .Select(x => JsonSerializer.Deserialize<Sample>(x, json)!).ToArray();
var corpus = Read("dev").ToDictionary(x => x.Id);
var data = reference.Results.Select(x => corpus[x.Id]).ToArray();
var warmup = Read("warmup").OrderBy(x => x.Text.Length).Take(3).ToArray();
const int clients = 8;
var loader = new ModelLoader(new() { MaxCpuConcurrency = 4, MaxControlledBytes = 8L << 30 },
    adapters: new(IndexTranslateRuntime.Adapter));
using var scheduler = loader.CpuScheduler;
using (var model = loader.Load(args[0]))
{
    await using var runtime = model.CreateInferenceRuntime(new()
    {
        WorkerCount = 1, MaxSessions = 1, MaxOperationStateBytes = 105L << 20, MaxRetainedInputBytes = 512 << 10,
        MaxTerminalRecords = 0, UseDedicatedWorkers = true
    });
    await using var session = runtime.CreateIndexTranslateContinuousSession(model);
    async Task<Measurement> Run(Sample[] samples)
    {
        var queue = Channel.CreateBounded<IndexTranslateTranslationItem>(clients);
        var output = new Row[samples.Length];
        int cursor = 0, taken = 0;
        var gate = new object();
        long revision = session.Snapshot.Revision;
        using var process = Process.GetCurrentProcess();
        long before = GC.GetTotalAllocatedBytes(true);
        var cpu = process.TotalProcessorTime;
        long origin = Stopwatch.GetTimestamp();

        async Task Client(int id)
        {
            while (true)
            {
                int index;
                double sent;
                IndexTranslateTranslationItem item;
                lock (gate)
                {
                    if (cursor == samples.Length) return;
                    index = cursor++;
                    sent = Stopwatch.GetElapsedTime(origin).TotalMilliseconds;
                    item = new(new(samples[index].Text));
                    if (!queue.Writer.TryWrite(item)) throw new InvalidOperationException("Queue overflow");
                }
                var answer = await item.Completion;
                double received = Stopwatch.GetElapsedTime(origin).TotalMilliseconds;
                output[index] = new(samples[index].Id, id, sent, received, item.PeakBatchSize, answer.Text,
                    answer.InputTokenCount, answer.TokenIds.ToArray(), answer.ForcedEos, answer.CacheCount);
            }
        }

        async Task Complete()
        {
            try { await Task.WhenAll(Enumerable.Range(0, clients).Select(Client)); }
            finally { queue.Writer.TryComplete(); }
        }

        var completion = Complete();
        while (await queue.Reader.WaitToReadAsync())
            taken += await session.DrainAsync(() => queue.Reader.TryRead(out var item) ? item : null);
        await completion;
        double seconds = Stopwatch.GetElapsedTime(origin).TotalSeconds;
        double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
        long allocated = GC.GetTotalAllocatedBytes(true) - before;
        process.Refresh();
        if (taken != samples.Length) throw new InvalidDataException("Count mismatch");
        return new(seconds, cpuMs, allocated, process.PeakWorkingSet64, scheduler.HighWaterCompute,
            session.Snapshot.Revision - revision, output);
    }

    await Run(warmup);
    var measured = await Run(data);
    foreach (var (a, b) in measured.Results.Zip(reference.Results))
        if (a.Id != b.Id || !a.Ids.SequenceEqual(b.Ids) || a.Text != b.Text || a.Cache != b.Cache ||
            a.Prompt != b.Prompt || a.Limit || b.Limit || a.PeakBatchSize is < 1 or > 3)
            throw new InvalidDataException("Drift " + a.Id);
    File.WriteAllText(args[1], JsonSerializer.Serialize(measured, json) + "\n");
    Console.WriteLine($"PASS {data.Length} complete translations, {measured.Seconds:F3}s, revision delta {measured.RevisionDelta}");
}
if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 ||
    scheduler.ActiveCompute != 0 || scheduler.HighWaterCompute > 4) throw new InvalidOperationException("Resource leak.");

internal record Sample(string Id, string Text);
internal record Report(Row[] Results);
internal record Row(string Id, int Client, double Sent, double Received, int PeakBatchSize, string Text,
    int Prompt, int[] Ids, bool Limit, int Cache);
internal record Measurement(double Seconds, double CpuMs, long Allocated, long Peak, int Permits, long RevisionDelta, Row[] Results);
