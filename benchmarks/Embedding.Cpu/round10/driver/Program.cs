using System.Diagnostics;
using System.Globalization;
using System.Numerics;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
#if JEV_BENCH_MAPPED
if (args is ["export", var models, var directory])
{
    Export.Run(models, directory);
    return;
}
#endif
if (args.Length is not (7 or 8))
    throw new ArgumentException("Driver <modelId> <model.safetensors> <input.tsv> <workers> <batchSize> <dest> <hexMask> [cpuLimit]");
const int clients = 8;
int cpuLimit = args.Length == 8 ? int.Parse(args[7]) : 4;
int workers = int.Parse(args[3]), batchSize = int.Parse(args[4]);
string dest = args[5];
uint mask = Convert.ToUInt32(args[6], 16);
if (cpuLimit is < 1 or > clients || workers < 1 || workers > cpuLimit ||
    batchSize is not (1 or 2 or 4 or 8) || BitOperations.PopCount(mask) != cpuLimit)
    throw new ArgumentException("Use 1-8 CPUs, one mask bit per CPU, at most one session per CPU and batches of 1/2/4/8.");
int active = Math.Min(workers, clients / batchSize);
using var proc = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux())
    proc.ProcessorAffinity = (nint)mask;
double Rss() { proc.Refresh(); return proc.WorkingSet64 / 1048576d; }

#if JEV_BENCH_INT8
bool int8 = Environment.GetEnvironmentVariable("MAOMI_BENCH_JEV_INT8") == "1";
#endif
#if JEV_BENCH_MAPPED
bool mapped = Environment.GetEnvironmentVariable("MAOMI_BENCH_JEV_MAP") == "1";
string path = Path.Combine(Environment.GetEnvironmentVariable("MAOMI_BENCH_JEV_DIR") ?? ".", args[0] + ".int8");
double PrivateMiB() { proc.Refresh(); return proc.PrivateMemorySize64 / 1048576d; }
double privateHot, privateSteady;
#endif
var adapter = args[0] switch
{
#if JEV_BENCH_INT8
#if JEV_BENCH_MAPPED
    "jevembed-kalm-mini" when int8 && mapped => JevEmbedRuntime.CreateQwen2Int8Adapter(path),
    "jevembed-qwen3-0.6b" when int8 && mapped => JevEmbedRuntime.CreateQwen3Int8Adapter(path),
#endif
    "jevembed-kalm-mini" when int8 => JevEmbedRuntime.Qwen2Int8Adapter,
    "jevembed-qwen3-0.6b" when int8 => JevEmbedRuntime.Qwen3Int8Adapter,
#endif
    "jevembed-kalm-mini" => JevEmbedRuntime.Qwen2Adapter,
    "jevembed-qwen3-0.6b" => JevEmbedRuntime.Qwen3Adapter,
    _ => throw new ArgumentException("Unknown JevEmbed model.")
};
var loader = new ModelLoader(new()
{
    MaxControlledBytes = 6L << 30,
    MaxCpuConcurrency = cpuLimit,
    CpuKernels = new() { AllowFp32Accumulation = true }
}, adapters: new ModelAdapterRegistry(adapter));
using var cpu = loader.CpuScheduler;
if (!loader.Kernels.UsesFp32Fma) throw new NotSupportedException("This comparison requires AVX2/FMA.");
double before = Rss();
var sw = Stopwatch.StartNew();
using var model = loader.Load(args[1]);
double load = sw.Elapsed.TotalMilliseconds, loaded = Rss();
#if JEV_BENCH_MAPPED
double privateLoaded = PrivateMiB();
#endif
var sessions = new JevEmbedSession[workers];
var lines = File.ReadAllLines(args[2]).Select(line => line.Split('\t'))
    .Select(x => (key: x[0], text: Encoding.UTF8.GetString(Convert.FromBase64String(x[1])))).ToArray();
var rows = lines.Where(x => x.key != "warm").ToArray();
var warm = lines.Where(x => x.key == "warm").ToArray();
if (warm.Length != 2 || rows.Length == 0) throw new InvalidDataException("Expected two warmups and measured rows.");
var output = new EmbeddingResult[rows.Length];
var submit = new double[rows.Length];
var start = new double[rows.Length];
var end = new double[rows.Length];
double session, first, firstRss, warmMs, hot, elapsed, core, steady, peak;
long high, alloc;
try
{
    for (int w = 0; w < workers; w++)
        sessions[w] = model.CreateJevEmbedSession(new() { RejectTruncation = true });
    session = Rss();
    sw.Restart();
    sessions[0].Run(warm[0].text);
    first = sw.Elapsed.TotalMilliseconds;
    firstRss = Rss();
    sessions[1 % workers].Run(warm[1].text);
    if (batchSize == 1)
        sessions[0].Run(warm[0].text);
    else
        sessions[0].RunBatch(Enumerable.Range(0, batchSize).Select(i => warm[i % 2].text).ToArray());
    warmMs = sw.Elapsed.TotalMilliseconds;
    hot = Rss();
#if JEV_BENCH_MAPPED
    privateHot = PrivateMiB();
#endif

    object gate = new();
    int next = 0, admitted = Math.Min(clients, rows.Length);
    ThreadPool.SetMinThreads(16, 16);
    Parallel.For(0, workers, _ => Thread.Sleep(2));
    alloc = GC.GetTotalAllocatedBytes(true);
    var t = proc.TotalProcessorTime;
    sw.Restart();
    Parallel.For(0, active, new ParallelOptions { MaxDegreeOfParallelism = active }, w =>
    {
        while (true)
        {
            int i, count;
            lock (gate)
            {
                if (next == rows.Length) return;
                i = next;
                count = Math.Min(batchSize, rows.Length - i);
                next += count;
                // At most eight rows can be owned by active workers in total.
                if (next > admitted) throw new InvalidOperationException("Admission window exceeded.");
                Array.Fill(start, sw.Elapsed.TotalMilliseconds, i, count);
            }
            if (batchSize == 1)
                output[i] = sessions[w].Run(rows[i].text);
            else
            {
                var texts = new string[count];
                for (int j = 0; j < count; j++) texts[j] = rows[i + j].text;
                var results = sessions[w].RunBatch(texts);
                if (results.Count != count) throw new InvalidDataException("Incomplete batch.");
                for (int j = 0; j < count; j++) output[i + j] = results[j];
            }
            lock (gate)
            {
                // All results become visible together. Each completion admits one new row.
                double done = sw.Elapsed.TotalMilliseconds;
                Array.Fill(end, done, i, count);
                int additions = Math.Min(count, rows.Length - admitted);
                Array.Fill(submit, done, admitted, additions);
                admitted += additions;
            }
        }
    });
    sw.Stop();
    elapsed = sw.Elapsed.TotalMilliseconds;
    core = (proc.TotalProcessorTime - t).TotalMilliseconds;
    alloc = GC.GetTotalAllocatedBytes(true) - alloc;
    high = loader.Budget.HighWaterBytes;
    steady = Rss();
#if JEV_BENCH_MAPPED
    privateSteady = PrivateMiB();
#endif
    peak = proc.PeakWorkingSet64 / 1048576d;
}
finally
{
    foreach (var s in sessions) s?.Dispose();
}
model.Dispose();
GC.Collect();
GC.WaitForPendingFinalizers();
GC.Collect();
double unloaded = Rss();
#if JEV_BENCH_MAPPED
double privateUnloaded = PrivateMiB();
#endif
if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || cpu.ActiveCompute != 0)
    throw new InvalidDataException("Resource leak.");
using var file = new BinaryWriter(File.Create(dest + ".bin"));
using var log = new StreamWriter(dest + ".csv");
log.WriteLine("key,tokens,truncated,submit,start,end,dim,batch");
for (int i = 0; i < rows.Length; i++)
{
    var r = output[i];
    if (r.Truncated) throw new InvalidDataException("Unexpected truncation.");
    log.WriteLine($"{rows[i].key},{r.TokenCount},{r.Truncated},{submit[i]:F5},{start[i]:F5},{end[i]:F5},{r.Vector.Count},{i / batchSize}");
    foreach (var value in r.Vector) file.Write(value);
}
#if JEV_BENCH_MAPPED
Console.WriteLine("ms,cpu,allocated,before,loadMs,loaded,sessions,warmMs,hot,steady,peak,unloaded,first,firstRss,high,privateLoadedMiB,privateHotMiB,privateSteadyMiB,privateUnloadedMiB");
Console.WriteLine($"{elapsed},{core},{alloc},{before},{load},{loaded},{session},{warmMs},{hot},{steady},{peak},{unloaded},{first},{firstRss},{high},{privateLoaded},{privateHot},{privateSteady},{privateUnloaded}");
#else
Console.WriteLine("ms,cpu,allocated,before,loadMs,loaded,sessions,warmMs,hot,steady,peak,unloaded,first,firstRss,high");
Console.WriteLine($"{elapsed},{core},{alloc},{before},{load},{loaded},{session},{warmMs},{hot},{steady},{peak},{unloaded},{first},{firstRss},{high}");
#endif
