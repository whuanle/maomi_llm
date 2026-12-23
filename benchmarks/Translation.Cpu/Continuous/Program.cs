using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

var json = new JsonSerializerOptions(JsonSerializerDefaults.Web);
var weights = new Weights(args[0], default);
var scheduler = new MemoryBudget(1L << 30, 8, 4).CpuScheduler;
int workers = int.Parse(args[3]);
int lanes = 8 / workers;
bool grouped = args[4] == "group";
var buffers = Enumerable.Range(0, workers).Select(_ => new Search.Group(weights, scheduler, grouped ? lanes : 1)).ToArray();
var pool = new ParallelOptions { MaxDegreeOfParallelism = workers };
Request[] Read(string path) => File.ReadLines(path).Select(line => JsonSerializer.Deserialize<Request>(line, json)!).ToArray();
var warm = Read(args[1]);
var input = Read(args[2]);
using var process = Process.GetCurrentProcess();
Run(warm);
var cpu = process.TotalProcessorTime;
var timer = Stopwatch.StartNew();
var results = Run(input);
timer.Stop();
process.Refresh();
var ms = (process.TotalProcessorTime - cpu).TotalMilliseconds;
var ok = results.Where(x => !x.Result.ReachedTokenLimit && !string.IsNullOrWhiteSpace(x.Result.Text)).ToArray();
var seconds = timer.Elapsed.TotalSeconds;
Console.WriteLine(JsonSerializer.Serialize(new
{
    summary = new
    {
        grouped, workers, lanes, clients = 8, seconds, success = ok.Length, rate = ok.Length / seconds,
        p95 = ok.OrderBy(x => x.Ms).ElementAt((int)Math.Ceiling(ok.Length * .95) - 1).Ms,
        cpuMs = ms, peak = process.PeakWorkingSet64, permits = scheduler.HighWaterCompute
    },
    results
}, json));

Timing[] Run(Request[] rows)
{
    int next = 0;
    var shift = new long[rows.Length];
    var result = new Timing[rows.Length];
    long start = Stopwatch.GetTimestamp();
    Array.Fill(shift, start, 0, Math.Min(8, rows.Length));
    object gate = new();
    int submitted = Math.Min(8, rows.Length);
    Parallel.For(0, workers, pool, index => scheduler.Execute(token =>
    {
        var group = buffers[index];
        while (true)
        {
            for (int lane = 0; lane < group.Count; lane++)
            {
                if (grouped && group.Active(lane)) continue;
                int id;
                lock (gate)
                {
                    if (next >= submitted) break;
                    id = next++;
                }
                long admitted = Stopwatch.GetTimestamp();
                var request = rows[id];
                if (grouped) group.Add(lane, id, admitted, request.Text, request.Target == "zh", token);
                else Finish(id, admitted, group.Single(request.Text, request.Target == "zh", token));
            }
            if (grouped)
            {
                if (!group.Step(Finish, token)) return;
            }
            else
            {
                lock (gate) if (next >= submitted) return;
            }
        }
    }));
    return result;

    void Finish(int id, long admitted, QingYiTranslationResult output)
    {
        long end = Stopwatch.GetTimestamp();
        result[id] = new(rows[id].Id, Stopwatch.GetElapsedTime(shift[id], admitted).TotalMilliseconds,
            Stopwatch.GetElapsedTime(shift[id], end).TotalMilliseconds, output);
        lock (gate)
        {
            if (submitted < rows.Length) shift[submitted++] = end;
        }
    }
}

record Request(string Id, string Text, string Target);
record Timing(string Id, double QueueMs, double Ms, QingYiTranslationResult Result);
