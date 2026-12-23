using System.Diagnostics;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

if (args.Length != 5) throw new ArgumentException("model input-directory output.json workers affinity");
using var process = Process.GetCurrentProcess();
if (OperatingSystem.IsLinux() || OperatingSystem.IsWindows()) process.ProcessorAffinity = int.Parse(args[4]);
var json = new JsonSerializerOptions(JsonSerializerDefaults.Web);
var options = new ParallelOptions { MaxDegreeOfParallelism = int.Parse(args[3]) };
using var translator = QingYiTranslationRuntime.Load(args[0]);
var results = new List<object>();
foreach (string direction in new[] { "en-zh", "zh-en" })
{
    string[] Read(string kind) => File.ReadAllLines(Path.Combine(args[1], $"{kind}.{direction}.jsonl"));
    var segments = Read("segments").Select(line => JsonSerializer.Deserialize<Segment>(line, json)!).ToDictionary(x => x.Id);
    var warm = JsonSerializer.Deserialize<Segment>(Read("warmup")[0], json)!;
    translator.Translate(warm.Text, warm.Source, warm.Target);
    foreach (string line in Read("long"))
    {
        var document = JsonSerializer.Deserialize<Document>(line, json)!;
        process.Refresh();
        var cpu = process.TotalProcessorTime;
        var timer = Stopwatch.StartNew();
        // The supplied alignments are the sentence boundaries. Slice the actual document,
        // verifying every character including the separators before starting any generation.
        int cursor = 0;
        var work = new List<Segment>();
        foreach (string id in document.Segments)
        {
            var sentence = segments[id];
            if (sentence.Document != document.DocumentId || sentence.Source != document.Source ||
                sentence.Target != document.Target || sentence.Paragraph < 1 || sentence.Sentence < 1)
                throw new InvalidDataException(id);
            while (cursor < document.Text.Length && char.IsWhiteSpace(document.Text[cursor])) cursor++;
            string text = document.Text.Substring(cursor, sentence.Text.Length);
            if (text != sentence.Text || (work.Count > 0 && (sentence.Paragraph < work[^1].Paragraph ||
                sentence.Paragraph == work[^1].Paragraph && sentence.Sentence <= work[^1].Sentence))) throw new InvalidDataException(id);
            work.Add(sentence with { Text = text });
            cursor += text.Length;
        }
        if (cursor != document.Text.Length || work.Select(x => x.Id).Distinct().Count() != work.Count)
            throw new InvalidDataException("Missing or duplicated segment");
#if TOKEN_BUDGET
        var chunks = new TokenBudget.Part[work.Count][];
        Parallel.For(0, work.Count, options, i =>
        {
            var item = work[i];
            chunks[i] = TokenBudget.Translate(translator, item.Text, item.Source, item.Target, 48, options.CancellationToken).ToArray();
            int cursor = 0;
            foreach (var part in chunks[i])
            {
                if (part.Start != cursor || part.Length == 0 || part.Translation.SourceTokenCount > 48)
                    throw new InvalidDataException(item.Id);
                cursor += part.Length;
            }
            if (cursor != item.Text.Length) throw new InvalidDataException(item.Id);
        });
        var translations = chunks.Select(parts => new QingYiTranslationResult(
            string.Join(document.Target == "en" ? " " : "", parts.Select(p => p.Translation.Text)),
            parts.Sum(p => p.Translation.SourceTokenCount), parts.Sum(p => p.Translation.GeneratedTokenCount),
            parts.Any(p => p.Translation.ReachedTokenLimit))).ToArray();
#elif CONTINUOUS
        var translations = new QingYiTranslationResult[work.Count];
        int workers = Math.Min(work.Count, options.MaxDegreeOfParallelism);
        Parallel.For(0, workers, options, lane =>
        {
            var texts = new List<string>();
            for (int i = lane; i < work.Count; i += workers) texts.Add(work[i].Text);
            var translated = translator.RunBatch(texts, document.Source, document.Target,
                cancellationToken: options.CancellationToken);
            for (int i = 0; i < translated.Count; i++) translations[lane + i * workers] = translated[i];
        });
#else
        var translations = new QingYiTranslationResult[work.Count];
        Parallel.For(0, work.Count, options, i =>
        {
            var item = work[i];
            translations[i] = translator.Run(item.Text, item.Source, item.Target);
            if (translations[i].SourceTokenCount > 512) throw new InvalidDataException(item.Id);
        });
#endif
        var assembled = new StringBuilder();
        for (int i = 0; i < work.Count; i++)
        {
            if (i > 0 && work[i - 1].Paragraph != work[i].Paragraph) assembled.Append("\n\n");
            else if (i > 0 && document.Target == "en") assembled.Append(' ');
            assembled.Append(translations[i].Text);
        }
        string output = assembled.ToString();
        timer.Stop();
        process.Refresh();
        var complete = translations.All(r => !r.ReachedTokenLimit && !string.IsNullOrWhiteSpace(r.Text));
        results.Add(new
        {
            document.Id, direction, document.RefTokens, ms = timer.Elapsed.TotalMilliseconds,
            cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds, process.PeakWorkingSet64, complete,
#if TOKEN_BUDGET
            chunks,
#endif
            output, rows = work.Select((s, i) => new { s.Id, s.Paragraph, s.Sentence, s.RefTokens, result = translations[i] }).ToArray()
        });
    }
}
File.WriteAllText(args[2], JsonSerializer.Serialize(results, json));

record Segment(string Id, string Document, int Paragraph, int Sentence, string Text, string Source, string Target, int RefTokens);
record Document(string Id, [property: System.Text.Json.Serialization.JsonPropertyName("document")] string DocumentId,
    string Text, string Source, string Target, int RefTokens, string[] Segments);
