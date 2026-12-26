using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime.Inference;

internal static class Timeline
{
    private record Sample(string Id, string Text);
    private record Pending(int Index, int Length, long Sent, int ArrivalBatch);
    private record Trace(List<int> Ids)
    {
        public long First, Last;
        public void Add(int value, long stamp)
        {
            if (value < 0) return;
            if (Ids.Count == 0) First = stamp;
            Ids.Add(value);
            Last = stamp;
        }
    }

    public static async Task Measure<TRequest, TResult>(string manifest, string family, Process process,
        Func<string, TRequest> request, Func<TRequest, InferenceTask<TResult>> single,
        Func<TRequest[], InferenceTask<IReadOnlyList<TResult>>> batch, Func<TResult, Output> convert, Func<string, int> count)
    {
        var json = new JsonSerializerOptions { PropertyNamingPolicy = JsonNamingPolicy.CamelCase };
        Sample[] Read(string path) => File.ReadLines(path).Select(line => JsonSerializer.Deserialize<Sample>(line, json)!).ToArray();
        var samples = Read(manifest);
        var warmup = Read(Environment.GetEnvironmentVariable("DECODER_WARMUP_FILE")!);
        int clients = int.Parse(Environment.GetEnvironmentVariable("DECODER_CLIENTS")!);
        string policy = Environment.GetEnvironmentVariable("DECODER_POLICY")!;
        if (policy is not ("single" or "fifo" or "bounded") || clients < 1 || samples.Length < clients ||
            samples.Select(s => s.Id).Distinct().Count() != samples.Length ||
            samples.Select(s => s.Text).Intersect(warmup.Select(s => s.Text)).Any())
            throw new InvalidDataException("Invalid queue configuration or overlapping input.");
        int width = policy == "single" ? 1 : 3;
        static async Task<T> Collect<T>(InferenceTask<T> task, Trace[] traces)
        {
            await foreach (var e in task.Events)
            {
                if (e.IsTerminal) continue;
                long stamp = Stopwatch.GetTimestamp();
                var delta = e.Delta!.Split(',');
                if (delta.Length != traces.Length) throw new InvalidDataException("Stream row count changed.");
                for (int i = 0; i < traces.Length; i++) traces[i].Add(int.Parse(delta[i]), stamp);
            }
            var result = await task.Completion;
            if (result.Status != InferenceTaskStatus.Completed)
                throw new InvalidOperationException($"{result.Status}: {result.Error?.Message}");
            return result.Output!;
        }

        async Task<Output[]> Run(Sample[] group, Trace[] traces)
        {
            var requests = group.Select(s => request(s.Text)).ToArray();
            if (requests.Length == 1) return [convert(await Collect(single(requests[0]), traces))];
            var result = await Collect(batch(requests), traces);
            return result.Select(convert).ToArray();
        }

        Trace[] NewTraces(Sample[] group) => group.Select(_ => new Trace([])).ToArray();
        foreach (var group in warmup.Chunk(Math.Min(width, clients))) await Run(group, NewTraces(group));
        var results = new object[samples.Length];
        var ready = new List<Pending>(clients);
        var latency = new List<double>();
        double ms(long start, long end) => Stopwatch.GetElapsedTime(start, end).TotalMilliseconds;
        int next = 0, batches = 0, steps = 0;
        long allocated = GC.GetTotalAllocatedBytes(true);
        TimeSpan cpu = process.TotalProcessorTime;
        long origin = Stopwatch.GetTimestamp();
        // Each completed client immediately submits one replacement. Refill only
        // after the entire batch has been delivered, even for an early EOS.
        void Refill(long sent)
        {
            while (next < samples.Length && ready.Count < clients)
            {
                int length = policy == "bounded" ? count(samples[next].Text) : 0;
                ready.Add(new(next++, length, sent, batches));
            }
        }
        Refill(origin);
        while (ready.Count > 0)
        {
            var jobs = policy == "bounded" ? Choose(ready, batches, clients) : ready.Take(width).ToArray();
            foreach (var job in jobs) ready.Remove(job);
            var group = jobs.Select(j => samples[j.Index]).ToArray();
            var traces = NewTraces(group);
            long admitted = Stopwatch.GetTimestamp();
            Output[]? output = null;
            string? error = null;
            try { output = await Run(group, traces); }
            catch (Exception e) { error = e.ToString(); }
            long delivered = Stopwatch.GetTimestamp();
            if (output != null && output.Length != jobs.Length) throw new InvalidDataException("Batch size changed.");
            steps += traces.Max(t => t.Ids.Count);
            for (int i = 0; i < jobs.Length; i++)
            {
                var job = jobs[i];
                var trace = traces[i];
                var item = output?[i];
                if (item != null && (item.Cache + 1 != item.Ids.Count || trace.Ids.Count == 0 ||
                    !item.Ids.Skip(item.Prompt).SequenceEqual(trace.Ids)))
                    throw new InvalidDataException("Stream or cache mismatch for " + group[i].Id);
                string status = item == null ? "error" : item.ForcedEos ? "limit" :
                    string.IsNullOrWhiteSpace(item.Text) ? "empty" : "ok";
                if (status == "ok") latency.Add(ms(job.Sent, delivered));
                results[job.Index] = new
                {
                    group[i].Id, batch = batches, slot = i, size = jobs.Length, skipped = batches - job.ArrivalBatch,
                    sent = ms(origin, job.Sent), admitted = ms(origin, admitted),
                    first = trace.First == 0 ? (double?)null : ms(origin, trace.First),
                    last = trace.Last == 0 ? (double?)null : ms(origin, trace.Last),
                    delivered = ms(origin, delivered), queueMs = ms(job.Sent, admitted),
                    ms = ms(job.Sent, delivered), status, output = item, error
                };
            }
            batches++;
            Refill(delivered);
        }
        double seconds = Stopwatch.GetElapsedTime(origin).TotalSeconds;
        double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
        long allocatedBytes = GC.GetTotalAllocatedBytes(true) - allocated;
        process.Refresh();
        latency.Sort();
        double? P(double p) => latency.Count == 0 ? null : latency[(int)Math.Ceiling(p * latency.Count) - 1];
        var summary = new
        {
            family, clients, policy, batches, steps, count = samples.Length, success = latency.Count, seconds,
            rate = latency.Count / seconds, cpuMs, busyCores = cpuMs / (1000 * seconds),
            allocatedBytes, peak = process.PeakWorkingSet64, p50 = P(.50), p95 = P(.95), p99 = P(.99)
        };
        Console.WriteLine(JsonSerializer.Serialize(new { summary, results }, json));
    }

    // Reserve slots for the oldest clients at the FIFO waiting bound.
    // The remaining choices need only consider consecutive windows by
    // prompt length: filling a gap cannot increase a window's range.
    private static Pending[] Choose(List<Pending> ready, int batch, int clients)
    {
        if (ready.Count <= 3) return ready.ToArray();
        int bound = (clients - 1) / 3;
        var due = ready.TakeWhile(p => batch - p.ArrivalBatch >= bound).Take(3).ToArray();
        if (due.Length == 3) return due;
        var sorted = ready.Skip(due.Length).OrderBy(p => p.Length).ToArray();
        int need = 3 - due.Length;
        var selected = Enumerable.Range(0, sorted.Length - need + 1)
            .Select(start => due.Concat(sorted.AsSpan(start, need).ToArray()).ToArray())
            .MinBy(group =>
            {
                int longest = group.Max(p => p.Length);
                return (longest - group.Min(p => p.Length), group.Sum(p => longest - p.Length),
                    group.Sum(p => p.Index));
            })!;
        return selected.OrderBy(p => p.Index).ToArray();
    }
}
