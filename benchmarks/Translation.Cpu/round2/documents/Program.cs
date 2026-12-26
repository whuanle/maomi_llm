using System.Diagnostics;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

if (args.Length != 4) throw new ArgumentException("model.bin data results.jsonl affinity");
using var process = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) process.ProcessorAffinity = int.Parse(args[3]);
var parallel = new ParallelOptions { MaxDegreeOfParallelism = 2 };
var json = new JsonSerializerOptions(JsonSerializerDefaults.Web);
using var translator = QingYiTranslationRuntime.Load(args[0]);
using var writer = new StreamWriter(File.Open(args[2], FileMode.CreateNew));
string[] policies = ["sentence", "forced", "clause"];
var documents = new List<Document>();
var segments = new Dictionary<string, Segment>();
foreach (string pair in new[] { "en-zh", "zh-en" })
{
    IEnumerable<T> Read<T>(string group) => File.ReadLines(Path.Combine(args[1], $"{group}.{pair}.jsonl"))
        .Select(line => JsonSerializer.Deserialize<T>(line, json)!);
    foreach (var segment in Read<Segment>("segments")) segments.Add(segment.Id, segment);
    documents.AddRange(Read<Document>("long"));
    var warm = Read<Segment>("warmup").Take(4).ToArray();
    Parallel.ForEach(warm, parallel, row => translator.Translate(row.Text, row.Source, row.Target));
}

TokenBudget.Part[] Translate(string policy, string text, string source, string target) => policy switch
{
    "sentence" => [new(0, text.Length, translator.Run(text, source, target))],
    "forced" => TokenBudget.Translate(translator, text, source, target, 48, default).ToArray(),
    "clause" => Clauses.Translate(translator, text, source, target, 48).ToArray(),
    _ => throw new ArgumentException(policy)
};

for (int round = 0; round < 3; round++)
{
    var order = documents.ToArray();
    new Random(20261223 + round).Shuffle(order);
    for (int position = 0; position < policies.Length; position++)
    {
        string policy = policies[(round + position) % policies.Length];
        double total = 0;
        foreach (var document in order)
        {
            process.Refresh();
            var cpu = process.TotalProcessorTime;
            long allocated = GC.GetTotalAllocatedBytes();
            var timer = Stopwatch.StartNew();
            var work = new List<Segment>();
            int cursor = 0;
            foreach (string id in document.Segments)
            {
                var sentence = segments[id];
                while (cursor < document.Text.Length && char.IsWhiteSpace(document.Text[cursor])) cursor++;
                string text = document.Text.Substring(cursor, sentence.Text.Length);
                if (text != sentence.Text || sentence.Source != document.Source || sentence.Target != document.Target)
                    throw new InvalidDataException(id);
                work.Add(sentence with { Text = text, Start = cursor });
                cursor += text.Length;
            }
            if (cursor != document.Text.Length) throw new InvalidDataException(document.Id);
            var chunks = new TokenBudget.Part[work.Count][];
            Parallel.For(0, work.Count, parallel, i =>
            {
                var item = work[i];
                chunks[i] = Translate(policy, item.Text, item.Source, item.Target);
            });
            var assembled = new StringBuilder();
            for (int i = 0; i < work.Count; i++)
            {
                if (i > 0 && work[i].Paragraph != work[i - 1].Paragraph) assembled.Append("\n\n");
                else if (i > 0 && document.Target == "en") assembled.Append(' ');
                assembled.AppendJoin(document.Target == "en" ? " " : "", chunks[i].Select(p => p.Translation.Text));
            }
            string output = assembled.ToString();
            timer.Stop();
            total += timer.Elapsed.TotalMilliseconds;
            allocated = GC.GetTotalAllocatedBytes() - allocated;
            process.Refresh();
            writer.WriteLine(JsonSerializer.Serialize(new
            {
                round, position, policy, document.Id, ms = timer.Elapsed.TotalMilliseconds,
                cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds, allocated, process.PeakWorkingSet64,
                output, rows = work.Select((s, i) => new { s.Id, s.Paragraph, s.Sentence, s.Start, parts = chunks[i] })
            }, json));
            writer.Flush();
        }
        Console.WriteLine($"{round} {policy} {total:F2} ms");
    }
}

// Separate synthetic probes. Identifiers, dates and units are near the middle of a long source.
var probes = new[]
{
    ("en", "zh", "Before you leave the office this evening please double check all of the items listed in the report for the customer named {{customer_id}} and send a copy to {name} only after the other members of the group have had an opportunity to read the entire draft."),
    ("zh", "en", "如果在测试开始之前网络连接出现故障，请联系负责处理系统错误的工程师并将等待时间调整为 250 ms，然后重新打开设置窗口，检查订单 AB-20491 的交易金额是否为 USD 89.50 并保存本次测试结果。"),
    ("en", "zh", "After reading all of the previous reports please send the final confirmation for the meeting scheduled on 2025-08-17 at 11:29 and let us know if you can walk the remaining 4.2 km to the station with the rest of the team this afternoon."),
    ("zh", "en", "为了保证下一次出发前能够收到正确的通知，请在核对所有乘客的个人信息之后将 {{order_id}} 和 {name} 一同填写在这张表格上，然后将填好的表格送到车站的服务中心并保留一份副本。")
};
foreach (var (source, target, text) in probes)
    foreach (string policy in policies)
        writer.WriteLine(JsonSerializer.Serialize(new { policy, source, target, text, parts = Translate(policy, text, source, target) }, json));

record Segment(string Id, string Text, string Source, string Target, int Paragraph, int Sentence, int Start = 0);
record Document(string Id, string Text, string Source, string Target, string[] Segments);
