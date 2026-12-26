using System.Diagnostics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using Maomi.LLM.Runtime.BM25;

// Create input strings before timing. Run one scenario per fresh process.
var scenario = Environment.GetEnvironmentVariable("BM25_CASE") ?? "zh-demo";
if (scenario is "mixed-10000" or "mixed-100000" or "mixed-1000000")
{
    Concurrent(scenario, int.Parse(scenario.AsSpan("mixed-".Length)));
    return;
}

var (zh, count) = scenario switch
{
    "en-demo" => (false, 3),
    "zh-demo" => (true, 2),
    "en-1000" => (false, 1_000),
    "zh-1000" => (true, 1_000),
    "en-10000" => (false, 10_000),
    "zh-10000" => (true, 10_000),
    _ => throw new ArgumentException(nameof(scenario))
};
var docs = Corpus(zh, count);
var query = zh ? "请假审批" : "How can I reset my password?";
int topK = zh ? 5 : 3;
using var process = Process.GetCurrentProcess();
long start = Stopwatch.GetTimestamp();
var index = new Bm25Index();
long initialized = Stopwatch.GetTimestamp();
foreach (var doc in docs)
    index.AddText(doc.Id, doc.Text, doc.Source);
long indexed = Stopwatch.GetTimestamp();
var first = index.Search(query, topK);
long searched = Stopwatch.GetTimestamp();

if (index.DocumentCount != count || index.ChunkCount != count || first.Count == 0)
    throw new InvalidDataException("Unexpected index size or empty result.");
string expected = count > 3 ? "00000" : zh ? "leave" : "account";
if (first[0].DocumentId != expected)
    throw new InvalidDataException($"Unexpected top hit {first[0].DocumentId}.");

var samples = new List<long>();
var cpu = process.TotalProcessorTime;
var window = Stopwatch.GetTimestamp();
do
{
    long tick = Stopwatch.GetTimestamp();
    var hits = index.Search(query, topK);
    samples.Add(Stopwatch.GetTimestamp() - tick);
    if (hits.Count != first.Count || hits[0].DocumentId != expected)
        throw new InvalidDataException("Inconsistent search result.");
} while (samples.Count < 3 || Stopwatch.GetElapsedTime(window).TotalSeconds < 1);
double wallMs = Stopwatch.GetElapsedTime(window).TotalMilliseconds;
double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
double peakMiB = PeakMiB(process);
GC.KeepAlive(index);
samples.Sort();
int n = samples.Count;
double us = 1_000_000d / Stopwatch.Frequency;
Console.WriteLine(JsonSerializer.Serialize(new
{
    scenario, query, topK, count, chunks = index.ChunkCount,
    textChars = docs.Sum(d => d.Text.Length),
    firstHits = first.Select(hit => new { hit.DocumentId, hit.Score }),
    runtime = Environment.Version.ToString(), vcpu = Environment.ProcessorCount,
    avx2 = Avx2.IsSupported, fma = Fma.IsSupported,
    initMs = Stopwatch.GetElapsedTime(start, initialized).TotalMilliseconds,
    addMs = Stopwatch.GetElapsedTime(initialized, indexed).TotalMilliseconds,
    buildMs = Stopwatch.GetElapsedTime(start, indexed).TotalMilliseconds,
    firstMs = Stopwatch.GetElapsedTime(indexed, searched).TotalMilliseconds,
    p50Us = us * (samples[(n - 1) / 2] + samples[n / 2]) / 2,
    p95Us = us * samples[(int)Math.Ceiling(n * .95) - 1],
    n, wallMs, cpuMs, cpuPercent = 100 * cpuMs / wallMs / Environment.ProcessorCount, peakMiB
}));

static Bm25Document[] Corpus(bool zh, int count)
{
    Bm25Document[] demo = zh
        ? [new("leave", "员工请假需先提交申请并由主管审批。", "员工手册.md"),
           new("expense", "报销需要发票，财务审核后付款。", "财务制度.md")]
        : [new("account", "Use the password reset link on the sign-in page.", "help.md"),
           new("invoice", "Find your monthly invoice in the billing menu.", "help.md"),
           new("api", "Error E401 means the access token expired.", "help.md")];
    if (count == demo.Length) return demo;

    // One in ten texts contains the query topic. The sequence number is indexed too.
    string[] texts = zh
        ? [demo[0].Text, demo[1].Text, "仓库签收退件后将安排退款。", "在账单历史中下载电子发票。",
           "在订阅设置中关闭自动续费。", "使用备用恢复码完成双重认证。", "单个附件的体积不能超过 25 MB。",
           "出库前可以修改收件地址。", "管理员可以在后台邀请其他团队成员。", "打开订单详情里的物流链接查询包裹进度。"]
        : [demo[0].Text, demo[1].Text, demo[2].Text, "Download the invoice in the billing history.",
           "Disable automatic renewal under subscription settings.", "Duplicate payments will be refunded automatically.",
           "Attachments must be smaller than 25 MB.", "Edit the shipping address before dispatch.",
           "Invite additional team members in the admin console.", "Export your data as an archive in privacy settings."];
    return Enumerable.Range(0, count).Select(i =>
        new Bm25Document($"{i:D5}", $"{texts[i % texts.Length]} {i:D5}")).ToArray();
}

static double PeakMiB(Process process)
{
    process.Refresh();
    return process.PeakWorkingSet64 / 1048576d;
}

static void Concurrent(string scenario, int count)
{
    const int seed = 1226, topK = 5, timeoutSeconds = 120;
    int clients = int.Parse(Environment.GetEnvironmentVariable("BM25_CLIENTS") ?? "8");
    int seconds = int.Parse(Environment.GetEnvironmentVariable("BM25_SECONDS") ?? "60");
    int writes = int.Parse(Environment.GetEnvironmentVariable("BM25_WRITE_PERCENT") ?? "0");
    if (clients is < 1 or > 128 || seconds is < 1 or > 3600 || writes is not (0 or 5))
        throw new ArgumentException("Expected 1..128 clients, 1..3600 seconds and 0 or 5 percent writes.");

    var rng = new Random(seed);
    var index = new Bm25Index(new()
    {
        MaxDocuments = count, MaxChunks = count, MaxTotalChars = checked(64 * count)
    });
    var build = Stopwatch.StartNew();
    for (int i = 0; i < count; i++)
    {
        // Reserve identical document IDs for writes at every concurrency level.
        string text = i < 128 ? "revision first" : i % 1000 == 999 ? "稀有 quasar" :
            i % 10 == 9 ? "条例 zebra" : rng.Next(4) switch
            {
                0 => "请假 审批 reset password",
                1 => "请假 审批 请假",
                2 => "reset password password",
                _ => "财务 invoice"
            };
        index.AddText(i.ToString("D7"), text);
    }
    build.Stop();
    // Replacements only change an unqueried document; its token count stays constant.
    string[] queries = ["请假 审批", "reset password", "稀有", "quasar", "火星", "unmatched", "条例", "zebra"];
    var expected = queries.Select(q => index.Search(q, topK)).ToArray();
    if (index.DocumentCount != count || index.ChunkCount != count ||
        expected.Where((hits, i) => hits.Count != (i is 4 or 5 ? 0 : topK)).Any() ||
        expected.Skip(6).Any(hits => hits.Any(h => h.Score != hits[0].Score)))
        throw new InvalidDataException("Unexpected index, missing hits or non-tied hits.");

    using var process = Process.GetCurrentProcess();
    using var ready = new CountdownEvent(clients);
    using var start = new ManualResetEventSlim(false);
    long deadline = 0;
    var workers = Enumerable.Range(0, clients).Select(id => Task.Factory.StartNew(() =>
    {
        string key = id.ToString("D7");
        var reads = new List<long>();
        var updates = new List<long>();
        int next = id, op = id;
        void Execute(bool measure)
        {
            bool update = writes != 0 && op++ % 20 == 0;
            long tick = Stopwatch.GetTimestamp();
            if (update)
            {
                index.AddText(key, (op / 20 & 1) == 0 ? "revision other" : "revision first");
                if (measure) updates.Add(Stopwatch.GetTimestamp() - tick);
            }
            else
            {
                int i = next++ % queries.Length;
                var hits = index.Search(queries[i], topK);
                long elapsed = Stopwatch.GetTimestamp() - tick;
                if (!hits.SequenceEqual(expected[i])) throw new InvalidDataException($"Changed result for {queries[i]}.");
                if (measure) reads.Add(elapsed);
            }
        }

        try
        {
            long warmup = Stopwatch.GetTimestamp() + 2 * Stopwatch.Frequency;
            do Execute(false); while (Stopwatch.GetTimestamp() < warmup);
        }
        finally { ready.Signal(); }
        next = op = id; // measured request sequence is independent of warm-up throughput
        if (!start.Wait(TimeSpan.FromSeconds(timeoutSeconds + 5)))
            throw new TimeoutException($"Client {id} timed out waiting for the measurement start.");
        long before = GC.GetAllocatedBytesForCurrentThread();
        do Execute(true); while (Stopwatch.GetTimestamp() < deadline);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        return (reads, updates, allocated);
    }, TaskCreationOptions.LongRunning)).ToArray();

    if (!ready.Wait(TimeSpan.FromSeconds(timeoutSeconds)))
        throw new TimeoutException($"BM25 warm-up timed out after {timeoutSeconds}s. {ready.CurrentCount}/{clients} clients are not ready.");
    var cpu = process.TotalProcessorTime;
    long window = Stopwatch.GetTimestamp();
    deadline = window + seconds * Stopwatch.Frequency;
    start.Set();
    if (!Task.WaitAll(workers, TimeSpan.FromSeconds(seconds + timeoutSeconds)))
        throw new TimeoutException($"BM25 measurement exceeded its {seconds}s window by {timeoutSeconds}s. " +
            $"{workers.Count(w => !w.IsCompleted)}/{clients} clients are still running. Check for blocked readers or writers.");
    double wall = Stopwatch.GetElapsedTime(window).TotalSeconds;
    double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
    double peakMiB = PeakMiB(process);
    GC.KeepAlive(index);

    var reads = workers.SelectMany(w => w.Result.reads).ToArray();
    var updates = workers.SelectMany(w => w.Result.updates).ToArray();
    if (workers.Any(w => w.Result.reads.Count == 0 || writes > 0 && w.Result.updates.Count == 0))
        throw new InvalidDataException("A client made no progress. Increase the measurement window.");
    int n = reads.Length + updates.Length;
    Console.WriteLine(JsonSerializer.Serialize(new
    {
        scenario, count, clients, writes, seconds, seed, topK, queries,
        runtime = Environment.Version.ToString(), vcpu = Environment.ProcessorCount,
        os = Environment.OSVersion.ToString(), buildMs = build.Elapsed.TotalMilliseconds,
        wall, cpuMs, peakMiB, n, ops = n / wall, cpuUsPerOp = cpuMs * 1000 / n,
        bytesPerOp = workers.Sum(w => w.Result.allocated) / (double)n,
        read = Stats(reads), write = Stats(updates), all = Stats([.. reads, .. updates]),
        firstHits = expected.Select(hits => hits.Select(h => new { h.DocumentId, h.Score }))
    }));

    static object? Stats(long[] values)
    {
        if (values.Length == 0) return null;
        Array.Sort(values);
        double Us(double p) => values[(int)Math.Ceiling(values.Length * p) - 1] * 1e6 / Stopwatch.Frequency;
        return new { n = values.Length, p50Us = Us(.50), p95Us = Us(.95), p99Us = Us(.99), maxUs = Us(1) };
    }
}
