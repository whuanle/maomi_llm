#if DECODER_CASES
using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime;

internal static class DocumentCases
{
    private record Item(string Id, string Text, string[] Checks, string? Document, int? Paragraph,
        int? Sentence, string? SubtitleId, int? StartMs, int? EndMs, string[]? Segments);

    internal static async Task Measure(string directory, bool reverse, Func<string, int> count,
        Func<string[], Task<Output[]>> run)
    {
        var json = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
        string pair = reverse ? "zh-en" : "en-zh";
        IEnumerable<Item> Read(string split) =>
            File.ReadLines(Path.Combine(directory, $"{split}.{pair}.jsonl"))
                .Select(line => JsonSerializer.Deserialize<Item>(line, json)!);
        object Inspect(Item item)
        {
            try { return new { item.Id, tokens = count(item.Text) }; }
            catch (Exception e) when (e is ArgumentException or EngineException)
            {
                return new { item.Id, rejected = e.GetType().Name, e.Message };
            }
        }

        static string Join(IEnumerable<(Item Item, string Text)> values, bool english) =>
            string.Join("\n\n", values.GroupBy(v => v.Item.Paragraph)
                .Select(group => string.Join(english ? " " : "", group.Select(v => v.Text))));

        async Task<object> Translate(Item[] items, Item? document)
        {
            var watch = Stopwatch.StartNew();
            if (document is not null && (!items.Select(i => i.Id).SequenceEqual(document.Segments!) ||
                Join(items.Select(i => (i, i.Text)), !reverse) != document.Text))
                throw new InvalidDataException("Document sentence order or original text mismatch.");

            var rows = new List<object>();
            var translated = new List<(Item, string)>();
            int complete = 0;
            foreach (var batch in items.Chunk(3))
            {
                var counts = batch.Select(i => count(i.Text)).ToArray();
                if (counts.Any(n => n > 512)) throw new InvalidDataException("Prompt outside model limit.");
                var outputs = await run(batch.Select(i => i.Text).ToArray());
                if (outputs.Length != batch.Length) throw new InvalidDataException("Wrong output count.");
                for (int i = 0; i < batch.Length; i++)
                {
                    var sample = batch[i];
                    var output = outputs[i];
                    if (counts[i] != output.Prompt || output.Cache + 1 != output.Ids.Count)
                        throw new InvalidDataException("Prompt count or cache mismatch.");
                    var missing = sample.Checks.Where(s => !output.Text.Contains(s, StringComparison.Ordinal)).ToArray();
                    string status = output.ForcedEos ? "limit" : string.IsNullOrWhiteSpace(output.Text) ? "empty" : "ok";
                    if (status == "ok") complete++;
                    rows.Add(new { sample.Id, sample.Document, sample.Paragraph, sample.Sentence, sample.SubtitleId,
                        sample.StartMs, sample.EndMs, status, missing, output });
                    translated.Add((sample, output.Text));
                }
            }
            string? joined = document is null ? null : Join(translated, reverse);
            watch.Stop();
            return new { id = document?.Id ?? "business", complete, count = rows.Count, ms = watch.Elapsed.TotalMilliseconds,
                joined, rows };
        }

        await run([Read("warmup").First().Text]);
        var invalid = Read("invalid").Concat(Read("context")).Select(Inspect).ToArray();
        var business = await Translate(Read("business").ToArray(), null);
        object? document = null;
        if (!reverse || Environment.GetEnvironmentVariable("DECODER_BOTH_DOCUMENTS") == "1")
        {
            var whole = Read("long").First();
            var segments = Read("segments").Where(s => s.Document == whole.Document).ToArray();
            document = await Translate(segments, whole);
        }
        Console.WriteLine(JsonSerializer.Serialize(new { pair, invalid, business, document }, json));
    }
}
#endif
