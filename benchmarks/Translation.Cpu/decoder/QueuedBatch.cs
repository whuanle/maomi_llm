using System.Diagnostics;
using System.Text.Json;
using System.Threading.Channels;

internal static class QueuedBatch
{
    private record Sample(string Id, string Text);
    private record Pending(int Index, long Sent, TaskCompletionSource Completion);
    private record Measurement(string Id, int Batch, int Size, double QueueMs, double Ms,
        string Status, Output? Output, string? Error);

    internal static async Task Measure(string manifest, string family, Process process, Func<string[], Task<Output[]>> run
#if DECODER_LENGTH
        , Func<string, int> count
#endif
    )
    {
        var json = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
        Sample[] Read(string file) => File.ReadLines(file).Select(line => JsonSerializer.Deserialize<Sample>(line, json)!).ToArray();
        var samples = Read(manifest);
        int clientCount = int.Parse(Environment.GetEnvironmentVariable("DECODER_CLIENTS") ?? "8");
        string? checkpoint = Environment.GetEnvironmentVariable("DECODER_CHECKPOINT");
        using var progress = checkpoint is null ? null : new StreamWriter(checkpoint, append: false) { AutoFlush = true };
        var warmup = Read(Environment.GetEnvironmentVariable("DECODER_WARMUP_FILE")!);
        if (clientCount < 1 || samples.Length < clientCount || samples.Select(s => s.Id).Distinct().Count() != samples.Length ||
            samples.Select(s => s.Text).Intersect(warmup.Select(s => s.Text)).Any())
            throw new InvalidDataException("Invalid queue manifest or overlapping warmup.");
        var first = Stopwatch.StartNew();
        await run([warmup[0].Text]);
        first.Stop();
        foreach (var group in warmup.Skip(1).Chunk(3))
            await run(group.Select(s => s.Text).ToArray());

        var channel = Channel.CreateBounded<Pending>(new BoundedChannelOptions(clientCount) { SingleReader = true });
#if DECODER_LENGTH
        var policy = Environment.GetEnvironmentVariable("DECODER_POLICY");
        if (policy is not ("fifo" or "nearest" or "aged")) throw new ArgumentException("Unknown queue policy.");
        var ready = new List<Pending>(clientCount);
        int[] lengths = new int[samples.Length];
        int[] waits = new int[samples.Length];
        var decisions = new List<object>();

        void Enqueue(Pending pending)
        {
            lengths[pending.Index] = count(samples[pending.Index].Text);
            ready.Add(pending);
        }
#endif
        var results = new Measurement[samples.Length];
        int next = 0;
        var initial = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        async Task Client()
        {
            while (true)
            {
                var signal = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                lock (channel)
                {
                    if (next == samples.Length) return;
                    if (!channel.Writer.TryWrite(new(next++, Stopwatch.GetTimestamp(), signal)))
                        throw new InvalidOperationException("More pending requests than clients.");
                    if (next == clientCount) initial.SetResult();
                }
                await signal.Task;
            }
        }

        long allocated = GC.GetTotalAllocatedBytes(true);
        var cpu = process.TotalProcessorTime;
        var wall = Stopwatch.StartNew();
        var clients = Enumerable.Range(0, clientCount).Select(_ => Client()).ToArray();
        await initial.Task;
        int batch = 0;
        for (int completed = 0; completed < samples.Length;)
        {
#if DECODER_LENGTH
            if (ready.Count == 0) Enqueue(await channel.Reader.ReadAsync());
            while (channel.Reader.TryRead(out var row)) Enqueue(row);
            int headLength = lengths[ready[0].Index];
            IEnumerable<Pending> ordered = ready;
            if (policy == "nearest")
                ordered = ready.OrderBy(job => Math.Abs(lengths[job.Index] - headLength));
            if (policy == "aged")
                ordered = ready.OrderBy(job => waits[job.Index] >= 2 ? -1 : Math.Abs(lengths[job.Index] - headLength));
            var group = ordered.Take(3).ToList();
            decisions.Add(new
            {
                batch, available = ready.Select(job => job.Index).ToArray(),
                selected = group.Select(job => job.Index).ToArray()
            });
            foreach (var job in group) ready.Remove(job);
            foreach (var job in ready) waits[job.Index]++;
#else
            var group = new List<Pending>(3) { await channel.Reader.ReadAsync() };
            while (group.Count < 3 && channel.Reader.TryRead(out var row)) group.Add(row);
#endif
            long admitted = Stopwatch.GetTimestamp();
            Output[]? outputs = null;
            string? error = null;
            try
            {
                outputs = await run(group.Select(job => samples[job.Index].Text).ToArray());
                if (outputs.Length != group.Count) throw new InvalidDataException("Wrong batch result length.");
            }
            catch (Exception exception)
            {
                outputs = null;
                error = exception.ToString();
            }
            long delivered = Stopwatch.GetTimestamp();
            for (int i = 0; i < group.Count; i++)
            {
                var job = group[i];
                var output = outputs?[i];
                string status = output is null ? "error" : output.ForcedEos ? "limit" :
                    string.IsNullOrWhiteSpace(output.Text) ? "empty" : "ok";
                results[job.Index] = new(samples[job.Index].Id, batch, group.Count,
                    Stopwatch.GetElapsedTime(job.Sent, admitted).TotalMilliseconds,
                    Stopwatch.GetElapsedTime(job.Sent, delivered).TotalMilliseconds, status, output, error);
                job.Completion.SetResult();
            }
            completed += group.Count;
            progress?.WriteLine(JsonSerializer.Serialize(group.Select(job => results[job.Index]), json));
            batch++;
        }
        await Task.WhenAll(clients);
        wall.Stop();
        double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
        long allocatedBytes = GC.GetTotalAllocatedBytes(true) - allocated;
        process.Refresh();
        var ok = results.Where(r => r.Status == "ok").OrderBy(r => r.Ms).ToArray();
        double? Percentile(double p) => ok.Length == 0 ? null : ok[(int)Math.Ceiling(ok.Length * p) - 1].Ms;
        var summary = new
        {
            family, clients = clientCount, batches = batch, firstMs = first.Elapsed.TotalMilliseconds,
            count = samples.Length, success = ok.Length, seconds = wall.Elapsed.TotalSeconds,
            rate = ok.Length / wall.Elapsed.TotalSeconds, cpuMs, busyCores = cpuMs / wall.Elapsed.TotalMilliseconds,
            allocatedBytes, peak = process.PeakWorkingSet64, rss = process.WorkingSet64,
            p50 = Percentile(.50), p95 = Percentile(.95), p99 = Percentile(.99)
        };
#if DECODER_LENGTH
        Console.WriteLine(JsonSerializer.Serialize(new { summary, results, policy, lengths, decisions }, json));
#else
        Console.WriteLine(JsonSerializer.Serialize(new { summary, results }, json));
#endif
    }
}
