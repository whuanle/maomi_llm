using System.Diagnostics;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using Maomi.LLM.Runtime.BM25;

// Create input strings before timing. Run one scenario per fresh Linux process.
var scenario = Environment.GetEnvironmentVariable("BM25_CASE") ?? "zh-demo";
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
double peakMiB = long.Parse(File.ReadLines("/proc/self/status")
    .First(line => line.StartsWith("VmHWM:", StringComparison.Ordinal))
    .Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)[1]) / 1024d;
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
