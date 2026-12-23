using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

if (args.Length != 7) throw new ArgumentException("weights input warmup output affinity clients size");
using var process = Process.GetCurrentProcess();
int mask = int.Parse(args[4]);
if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) process.ProcessorAffinity = mask;
int clients = int.Parse(args[5]), size = int.Parse(args[6]);
if (size < 1 || clients < size || clients % size != 0) throw new ArgumentException("Require equal-sized client groups.");
var json = new JsonSerializerOptions(JsonSerializerDefaults.Web);
Input[] Read(string path) => File.ReadLines(path).Select(s => JsonSerializer.Deserialize<Input>(s, json)!).ToArray();
var inputs = Read(args[1]);
var warm = Read(args[2]);
string source = inputs[0].Source, target = inputs[0].Target;
if (inputs.Concat(warm).Any(r => r.Source != source || r.Target != target) ||
    inputs.Select(r => r.Text).Intersect(warm.Select(r => r.Text)).Any())
    throw new InvalidDataException();
int cores = System.Numerics.BitOperations.PopCount((uint)mask);
var budget = new MemoryBudget(404L << 20, 8, Math.Min(4, cores));
var loading = Stopwatch.StartNew();
using var engine = QingYiTranslationRuntime.LoadWithBudget(args[0], budget);
loading.Stop();
process.Refresh();
long loaded = process.WorkingSet64;
var cold = Stopwatch.StartNew();
engine.Run(warm[0].Text, source, target);
cold.Stop();
if (size == 1)
    foreach (var item in warm.Skip(1)) engine.Run(item.Text, source, target);
else
    engine.RunBatch(warm.Skip(1).Select(x => x.Text).ToArray(), source, target);
var results = new Measurement[inputs.Length];
int next = 0;
using var start = new ManualResetEventSlim();
using var ready = new CountdownEvent(clients / size);
using var gate = new SemaphoreSlim(Math.Min(cores, 4));
var jobs = Enumerable.Range(0, clients / size).Select(_ => Task.Factory.StartNew(() =>
{
    ready.Signal();
    start.Wait();
    while (true)
    {
        int index = Interlocked.Add(ref next, size) - size;
        if (index >= inputs.Length) break;
        long sent = Stopwatch.GetTimestamp();
        gate.WaitAsync().GetAwaiter().GetResult();
        long admitted = Stopwatch.GetTimestamp();
        try
        {
            int count = Math.Min(size, inputs.Length - index);
            IReadOnlyList<QingYiTranslationResult> output;
            if (size == 1) output = [engine.Run(inputs[index].Text, source, target)];
            else
            {
                var texts = new string[count];
                for (int i = 0; i < count; i++) texts[i] = inputs[index + i].Text;
                output = engine.RunBatch(texts, source, target);
            }
            double ms = Stopwatch.GetElapsedTime(sent).TotalMilliseconds;
            for (int i = 0; i < count; i++)
            {
                var item = inputs[index + i];
                var r = output[i];
                string status = r.ReachedTokenLimit ? "limit" : string.IsNullOrWhiteSpace(r.Text) ? "empty" : "ok";
                results[index + i] = new(item.Id, item.Group, source, target, item.Text.EnumerateRunes().Count(),
                    index / size, count, Stopwatch.GetElapsedTime(sent, admitted).TotalMilliseconds, ms, status,
                    new(r.Text, r.SourceTokenCount, r.SourceTokenCount, r.GeneratedTokenCount, r.ReachedTokenLimit));
            }
        }
        finally { gate.Release(); }
    }
}, TaskCreationOptions.LongRunning)).ToArray();
ready.Wait();
process.Refresh();
long allocated = GC.GetTotalAllocatedBytes(true);
var before = process.TotalProcessorTime;
var timer = Stopwatch.StartNew();
start.Set();
Task.WaitAll(jobs);
timer.Stop();
process.Refresh();
double cpuMs = (process.TotalProcessorTime - before).TotalMilliseconds;
long allocatedBytes = GC.GetTotalAllocatedBytes(true) - allocated;
long rss = process.WorkingSet64, peak = process.PeakWorkingSet64;
engine.Dispose();
if (budget.ReservedBytes != 0 || budget.ActiveSessions != 0) throw new InvalidOperationException("Lease leak.");
var success = results.Where(x => x.Status == "ok").OrderBy(x => x.Ms).ToArray();
double seconds = timer.Elapsed.TotalSeconds;
var summary = new
{
    assembly = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(typeof(QingYiTranslator).Assembly.Location))),
    family = "qingyi", affinity = mask, clients, size, beam = 2, cores, loadMs = loading.Elapsed.TotalMilliseconds,
    firstMs = cold.Elapsed.TotalMilliseconds, loaded, seconds, cpuMs, allocatedBytes, peak, rss,
    budgetPeak = budget.HighWaterBytes, permits = budget.CpuScheduler.HighWaterCompute,
    count = results.Length, success = success.Length, rate = success.Length / seconds,
    p95 = success.Length == 0 ? (double?)null : success[(int)Math.Ceiling(success.Length * .95) - 1].Ms
};
File.WriteAllText(args[3], JsonSerializer.Serialize(new { summary, results }, json));
Console.WriteLine(JsonSerializer.Serialize(summary, json));

record Input(string Id, string Group, string Source, string Target, string Text);
record Output(string Text, int SourceTokens, int InputTokens, int Generated, bool Limit, int[]? Ids = null);
record Measurement(string Id, string Group, string Source, string Target, int Chars, int Batch,
    int Size, double QueueMs, double Ms, string Status, Output Output);
