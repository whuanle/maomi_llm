using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Translation;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;

static partial class Suite
{
    private static void CheckAttention(CpuKernelDispatch cpu)
    {
        using var scheduler = new CpuScheduler(4, 0);
        var parallel = new ParallelAttention(scheduler, 4, cpu, HunyuanModel.AttendRows);
        var random = new Random(492);
        CheckGroupedAttention(cpu, random);
        foreach (var (rows, past) in new[] { (16, 0), (17, 9), (99, 0), (31, 640) })
        {
            int total = past + rows;
            float[] q = new float[rows * 2048], k = new float[total * 512], v = new float[total * 512];
            float[] expected = new float[q.Length], actual = new float[q.Length + 2];
            foreach (var data in new[] { q, k, v })
                for (int i = 0; i < data.Length; i++) data[i] = random.NextSingle() - .5f;
            Array.Fill(actual, float.NaN);
            HunyuanModel.AttendRows(CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }), q, k, v, expected, new float[total], rows, past, default);
            bool Try() => parallel.TryRun(q, k, v, actual.AsSpan(1, q.Length), rows, total, default);
            Check.True(!Try(), "the caller must own a permit");
            scheduler.Execute(ct =>
            {
                Check.True(!parallel.TryRun(q.AsSpan(0, 2048), k, v, actual.AsSpan(1, 2048), 1, total, ct), "decode stays local");
                Check.True(!parallel.TryRun(q.AsSpan(0, 15 * 2048), k, v, actual.AsSpan(1, 15 * 2048), 15, total, ct),
                    "below the prefill threshold");
                Check.Throws<ArgumentException>(() => parallel.TryRun(q, k, v.AsSpan(1), expected, rows, total, ct),
                    "mismatched cache lengths");
                Check.Throws<ArgumentException>(() => parallel.TryRun(q, k, v, q, rows, total, ct), "aliased output");
                Check.Throws<ArgumentException>(() => parallel.TryRun(q, k, v, expected, rows, 672, ct), "bounded score scratch");
                Check.Throws<OperationCanceledException>(() => parallel.TryRun(q, k, v, expected, rows, total, new(true)), "before admission");
                Check.True(Try(), "prefill admitted");
            });
            Check.True(float.IsNaN(actual[0]) && float.IsNaN(actual[^1]), "attention output guards");
            Check.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(
                MemoryMarshal.AsBytes(actual.AsSpan(1, q.Length))), "every causal row is bit-exact");
            Check.Equal(0, scheduler.ActiveCompute, "helpers drained");
        }

        // Exercise the owner-only path even with outstanding thread-pool callbacks.
        var queued = new Queue<IThreadPoolWorkItem>();
        using var stop = new CancellationTokenSource();
        bool cancel = true;
        var blocked = new ParallelAttention(scheduler, 4, cpu, (_, _, _, _, output, scores, count, first, token) =>
        {
            Check.Equal(513, scores.Length, "bounded per-worker scores");
            if (cancel) { stop.Cancel(); token.ThrowIfCancellationRequested(); }
            for (int r = 0; r < count; r++) output.Slice(r * 2048, 2048).Fill(first + r + 1);
        }, item => { queued.Enqueue(item); return true; });
        var x = new float[513 * 2048];
        var cache = new float[513 * 128];
        var y = new float[x.Length];
        using (var serial = new CpuScheduler(1, 0))
        {
            var saturated = new ParallelAttention(serial, 4, cpu, HunyuanModel.AttendRows);
            serial.Execute(ct => Check.True(!saturated.TryRun(x, cache, cache, y, 513, 513, ct),
                "no worker available beyond the caller"));
        }
        scheduler.Execute(ct =>
        {
            Check.Throws<OperationCanceledException>(() => blocked.TryRun(x, cache, cache, y, 513, 513, stop.Token),
                "cancellation while draining");
            cancel = false;
            Check.True(blocked.TryRun(x, cache, cache, y, 513, 513, ct), "immediate retry");
            for (int row = 0; row < 513; row++)
            {
                Check.True(y.AsSpan(row * 2048, 2048).IndexOfAnyExcept(row + 1f) < 0,
                    "caller completed the entire prefill without helpers");
            }
            Check.Equal(3, queued.Count, "helper requests bounded across cancellation and reuse");
        });
        Array.Fill(y, -1);
        while (queued.TryDequeue(out var work)) work.Execute();
        Check.True(y.AsSpan().IndexOfAnyExcept(-1f) < 0 && scheduler.ActiveCompute == 0, "late callbacks cannot write");
        Console.WriteLine("PASS causal attention boundaries, serial parity, recovery and late callbacks");
    }

    // Independent scalar reference for all three token-major KV layouts.
    private static void CheckGroupedAttention(CpuKernelDispatch cpu, Random random)
    {
        foreach (var (kvHeads, index) in new[] { (1, false), (4, false), (2, true) })
        foreach (var (rows, past) in new[] { (8, 0), (1, 10), (4, 62), (1, 670) })
        {
            int total = past + rows, width = index ? 256 : 128, stride = kvHeads * width;
            float[] q = new float[rows * 2048], k = new float[total * stride], v = new float[k.Length];
            foreach (var data in new[] { q, k, v })
                for (int i = 0; i < data.Length; i++) data[i] = random.NextSingle() * 4 - 2;
            var keys = k.ToArray();
            var values = v.ToArray();
            var actual = new float[q.Length];
            var expected = new float[q.Length];
            var scores = new float[total];
            Check.True(GroupedAttention.TryRun(cpu, q, k, v, actual, scores, rows, past, kvHeads, index, default),
                "SIMD grouped attention");
            Check.True(keys.AsSpan().SequenceEqual(k) && values.AsSpan().SequenceEqual(v), "immutable KV");
            float scale = 1f / MathF.Sqrt(width);
            for (int r = 0; r < rows; r++)
            for (int h = 0; h < 2048 / width; h++)
            {
                int n = past + r + 1, start = r * 2048 + h * width;
                int offset = h / (2048 / width / kvHeads) * width;
                float max = float.NegativeInfinity;
                for (int token = 0; token < n; token++)
                {
                    double dot = 0;
                    for (int d = 0; d < width; d++)
                        dot += (double)q[start + d] * k[token * stride + offset + d];
                    scores[token] = index ? (float)dot * scale : (float)(dot * scale);
                    max = MathF.Max(scores[token], max);
                }
                double sum = 0;
                for (int token = 0; token < n; token++)
                    sum += scores[token] = index ? MathF.Exp(scores[token] - max)
                        : (float)Math.Exp((double)scores[token] - max);
                if (index)
                {
                    for (int token = 0; token < n; token++) scores[token] = (float)(scores[token] / sum);
                    sum = 1;
                }
                for (int d = 0; d < width; d++)
                {
                    double weighted = 0;
                    for (int token = 0; token < n; token++)
                        weighted += (double)scores[token] * v[token * stride + offset + d];
                    expected[start + d] = (float)(weighted / sum);
                }
            }
            Check.True(MemoryMarshal.AsBytes(actual.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())),
                $"grouped scores and values {kvHeads}/{index}/{rows}/{past}");
        }
    }
}
