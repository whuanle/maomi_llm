using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.BM25;

internal static class MlqaBenchmark
{
    internal static void Run(string file, int clients, int rounds)
    {
        if (clients is < 1 or > 32 || rounds < 1) throw new ArgumentOutOfRangeException();
        using var process = Process.GetCurrentProcess();
        var index = new Bm25Index();
        var queries = new List<string>();
        var sources = new List<string>();
        string digest;
        using (var stream = File.OpenRead(file))
        {
            digest = Convert.ToHexString(SHA256.HashData(stream));
            stream.Position = 0;
            using var doc = JsonDocument.Parse(stream);
            foreach (var article in doc.RootElement.GetProperty("data").EnumerateArray())
            foreach (var paragraph in article.GetProperty("paragraphs").EnumerateArray())
            {
                var id = index.DocumentCount.ToString("D6", CultureInfo.InvariantCulture);
                index.AddText(id, paragraph.GetProperty("context").GetString()!);
                foreach (var qa in paragraph.GetProperty("qas").EnumerateArray())
                {
                    queries.Add(qa.GetProperty("question").GetString()!);
                    sources.Add(id);
                }
            }
        }
        if (queries.Count < clients) throw new InvalidDataException("Too few questions.");
        var liveBytes = GC.GetTotalMemory(true);
        var build = Stopwatch.StartNew();
        var snapshot = index.CreateSearchSnapshot();
        build.Stop();
        var bothBytes = GC.GetTotalMemory(true);
        IReadOnlyList<Bm25SearchResult> Search(bool frozen, int i) =>
            frozen ? snapshot.Search(queries[i]) : index.Search(queries[i]);

        // Each query is evaluated once per pass. Keep the complete oracle outside the timed window.
        var expected = new IReadOnlyList<Bm25SearchResult>[queries.Count];
        int hits = 0;
        for (int i = 0; i < queries.Count; i++)
        {
            expected[i] = Search(false, i);
            if (!expected[i].SequenceEqual(Search(true, i))) throw new InvalidDataException($"Warm-up {i}");
            if (expected[i].Any(x => x.DocumentId == sources[i])) hits++;
        }
        Console.WriteLine(JsonSerializer.Serialize(new { file = Path.GetFileName(file), digest,
            index.DocumentCount, index.ChunkCount, clients, rounds, questions = queries.Count,
            hits, liveBytes, bothBytes, snapshotMs = build.Elapsed.TotalMilliseconds }));

        int[] order = Enumerable.Range(0, queries.Count).ToArray();
        for (int round = 0; round < rounds; round++)
        {
            new Random(1226 + round).Shuffle(order);
            for (int pass = 0; pass < 2; pass++)
            {
                bool frozen = (round + pass) % 2 != 0;
                var actual = new IReadOnlyList<Bm25SearchResult>[queries.Count];
                var times = new double[queries.Count];
                using var ready = new CountdownEvent(clients);
                using var go = new ManualResetEventSlim();
                var tasks = Enumerable.Range(0, clients).Select(worker => Task.Factory.StartNew(() =>
                {
                    ready.Signal();
                    if (!go.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException("Start gate");
                    for (int j = worker; j < order.Length; j += clients)
                    {
                        int i = order[j];
                        long stamp = Stopwatch.GetTimestamp();
                        actual[i] = Search(frozen, i);
                        times[i] = Stopwatch.GetElapsedTime(stamp).TotalMilliseconds;
                    }
                }, TaskCreationOptions.LongRunning)).ToArray();
                if (!ready.Wait(TimeSpan.FromSeconds(20))) throw new TimeoutException("Worker launch");
                var before = process.TotalProcessorTime;
                long bytes = GC.GetTotalAllocatedBytes(true);
                var timer = Stopwatch.StartNew();
                go.Set();
                if (!Task.WaitAll(tasks, TimeSpan.FromMinutes(5))) throw new TimeoutException("Search pass");
                timer.Stop();
                long allocated = GC.GetTotalAllocatedBytes(true) - bytes;
                var cpu = (process.TotalProcessorTime - before).TotalMilliseconds;
                for (int i = 0; i < queries.Count; i++)
                    if (!actual[i].SequenceEqual(expected[i])) throw new InvalidDataException($"Search {i}");
                Array.Sort(times);
                Console.WriteLine(JsonSerializer.Serialize(new { round, frozen,
                    qps = queries.Count / timer.Elapsed.TotalSeconds,
                    p95ms = times[(int)Math.Ceiling(times.Length * .95) - 1],
                    cpuMsPerQuery = cpu / queries.Count, bytesPerQuery = (double)allocated / queries.Count }));
            }
        }
        GC.KeepAlive(index);
        GC.KeepAlive(snapshot);
    }
}
