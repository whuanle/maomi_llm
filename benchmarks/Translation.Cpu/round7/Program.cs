using System.Diagnostics;
using System.Text.Json;
using System.Threading.Channels;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using static Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateTranslationProgram;

if (args.Length != 5) throw new ArgumentException("weights manifest warmup fifo|rolling|compact|test clients");
var json = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
Sample[] Read(string path) => File.ReadLines(path).Select(line => JsonSerializer.Deserialize<Sample>(line, json)!).ToArray();
var data = Read(args[1]);
var warmup = Read(args[2]);
var policy = args[3];
int clients = int.Parse(args[4]);
if (policy is not ("fifo" or "rolling" or "compact" or "test") || clients is < 1 or > 32 ||
    data.Length < clients || data.Select(x => x.Id).Distinct().Count() != data.Length ||
    data.Select(x => x.Text).Intersect(warmup.Select(x => x.Text)).Any() ||
    data.Concat(warmup).Any(x => string.IsNullOrWhiteSpace(x.Text) || x.Text.Length > 65536))
    throw new InvalidDataException("Invalid corpus or configuration.");
var loader = new ModelLoader(new() { MaxCpuConcurrency = 4, MaxControlledBytes = 8L << 30 },
    adapters: new(IndexTranslateRuntime.Adapter));
using var scheduler = loader.CpuScheduler;
using (var model = loader.Load(args[0]))
{
    await using var runtime = model.CreateInferenceRuntime(new()
    {
        WorkerCount = 1, MaxSessions = 3, MaxOperationStateBytes = 110L << 20,
        MaxTerminalRecords = 0, UseDedicatedWorkers = true
    });
    await using var single = runtime.CreateIndexTranslateTranslationSession(model);
    await using var batch = runtime.CreateIndexTranslateTranslationBatchSession(model);
    bool compact = policy == "compact";
    var program = new IndexTranslateTranslationProgram(model,
        compact ? new() { ReuseLinearState = true, MaxRetainedLinearStates = 3 } : null);
    var rolling = new Rolling(program, compact ? 3 * program.CacheCapacity : null);
    await using var stream = runtime.CreateSession(model, IndexTranslateRuntime.Adapter, rolling,
        new() { KvCacheLayout = new(6, 2, 256, 3 * program.CacheCapacity, Maomi.LLM.Runtime.State.KvCacheElementType.Float32) });
    static async Task<T> Value<T>(InferenceTask<T> task)
    {
        var result = await task.Completion;
        if (result.Status != InferenceTaskStatus.Completed)
            throw new InvalidOperationException(result.Error?.Message ?? result.Status.ToString());
        return result.Output!;
    }

    if (policy == "test")
    {
        await Tests.Check(single, batch, stream, data[0].Text);
    }
    else
    {
        async Task<object> Measure(Sample[] samples)
        {
            var queue = Channel.CreateBounded<Job>(clients);
            int cursor = 0, windows = 0, steps = 0;
            int initialWindows = rolling.Windows, initialSteps = rolling.Steps, initialRefills = rolling.Refills;
            var results = new Row[samples.Length];
            var gate = new object();
            using var process = Process.GetCurrentProcess();
            long before = GC.GetTotalAllocatedBytes(true);
            TimeSpan cpu = process.TotalProcessorTime;
            long origin = Stopwatch.GetTimestamp();
            double Ms(long tick) => Stopwatch.GetElapsedTime(origin, tick).TotalMilliseconds;
            async Task Client(int client)
            {
                while (true)
                {
                    Job job;
                    int index;
                    long sent;
                    lock (gate)
                    {
                        if (cursor == samples.Length) return;
                        index = cursor++;
                        sent = Stopwatch.GetTimestamp();
                        job = new Job(new(samples[index].Text));
                        if (!queue.Writer.TryWrite(job)) throw new InvalidOperationException("Queue overflow.");
                    }
                    var answer = await job.Reply.Task;
                    long received = Stopwatch.GetTimestamp();
                    results[index] = new(samples[index].Id, client, job.Window, job.Neighbours,
                        Ms(sent), Ms(job.Admitted), Ms(received), answer.Text, answer.InputTokenCount,
                        answer.TokenIds.ToArray(), answer.ForcedEos, answer.CacheCount);
                }
            }
            async Task Complete()
            {
                try { await Task.WhenAll(Enumerable.Range(0, clients).Select(Client)); }
                finally { queue.Writer.TryComplete(); }
            }
            Task completion = Complete();
            while (await queue.Reader.WaitToReadAsync())
            {
                if (policy is "rolling" or "compact")
                {
                    stream.ResetSession(0);
                    await Value(stream.Submit(queue.Reader));
                    continue;
                }
                var group = new List<Job>(3);
                while (group.Count < 3 && queue.Reader.TryRead(out var job)) group.Add(job);
                windows++;
                long start = Stopwatch.GetTimestamp();
                foreach (var job in group) { job.Admitted = start; job.Window = windows; }
                IReadOnlyList<IndexTranslateTranslationResult> outputs = group.Count == 1
                    ? [await Value(single.Submit(group[0].Request))]
                    : await Value(batch.Submit(group.Select(x => x.Request).ToArray()));
                steps += outputs.Max(o => o.GeneratedTokenCount) - 1;
                for (int i = 0; i < group.Count; i++) group[i].Reply.SetResult(outputs[i]);
            }
            await completion;
            double seconds = Stopwatch.GetElapsedTime(origin).TotalSeconds;
            double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
            long allocated = GC.GetTotalAllocatedBytes(true) - before;
            process.Refresh();
            if (results.Any(r => r.Limit || string.IsNullOrWhiteSpace(r.Text) || r.Cache + 1 != r.Ids.Length))
                throw new InvalidDataException("Unsuccessful response.");
            return new
            {
                policy, clients, seconds, cpuMs, allocated, peak = process.PeakWorkingSet64,
                permits = scheduler.HighWaterCompute, windows = windows + rolling.Windows - initialWindows,
                steps = steps + rolling.Steps - initialSteps, refills = rolling.Refills - initialRefills, results
            };
        }
        await Measure(warmup);
        Console.WriteLine(JsonSerializer.Serialize(await Measure(data), json));
    }
}
if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 ||
    scheduler.ActiveCompute != 0 || scheduler.HighWaterCompute > 4) throw new InvalidOperationException("Resource leak.");

internal record Sample(string Id, string Text);
internal record Row(string Id, int Client, int Window, int Neighbours, double Sent, double Admitted,
    double Received, string Text, int Prompt, int[] Ids, bool Limit, int Cache);
