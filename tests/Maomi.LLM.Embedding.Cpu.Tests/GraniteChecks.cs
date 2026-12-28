using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;

internal static class GraniteChecks
{
    internal static void Run()
    {
        var random = new Random(261226);
        float[] Values(int count) => Enumerable.Range(0, count).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        foreach (var (head, theta) in new[] { (32, 80000), (32, 10000), (64, 1000) })
        {
            var table = new EncoderRotary(head, 512, theta);
            var input = Values(512 * head * 12);
            var expected = (float[])input.Clone();
            var actual = (float[])input.Clone();
            int half = head / 2;
            for (int pos = 0; pos < input.Length; pos += head)
            for (int d = 0; d < half; d++)
            {
                float angle = pos / (head * 12) * (1 / MathF.Pow(theta, (float)(d * 2) / head));
                float c = MathF.Cos(angle), s = MathF.Sin(angle);
                int p = pos + d;
                expected[p] = input[p] * c - input[p + half] * s;
                expected[p + half] = input[p + half] * c + input[p] * s;
            }
            table.Apply(actual, 512, head * 12, true, default);
            table.Apply(input, 512, head * 12, false, default);
            if (!actual.AsSpan().SequenceEqual(expected) || !input.AsSpan().SequenceEqual(expected))
                throw new InvalidDataException("Rotary mismatch.");
        }
        Console.WriteLine("PASS Rotary positions 0..511 at all three frequencies.");

        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        if (!cpu.UsesFp32Fma) return;
        using var scheduler = new CpuScheduler(4);
        using var single = new CpuScheduler(1);
        var parallel = new EncoderAttention(scheduler, cpu, queue: null);
        var serial = new EncoderAttention(single, cpu, queue: null);
        const int heads = 12, width = 32;
        foreach (int n in new[] { 8, 63, 64, 65, 66, 67, 79, 80, 81, 127, 128, 129, 130, 159, 160, 161, 511, 512 })
        {
            int size = n * heads * width;
            var q = Values(size);
            var k = Values(size);
            var v = Values(size);
            var kp = new float[size];
            var vp = new float[size];
            var result = new float[size];
            var other = new float[size];
            if (parallel.UsesPackedWindow(n, 1, true) || parallel.UsesPackedWindow(n, n, false) ||
                parallel.UsesPackedWindow(n, n, true) != (n > 65)) throw new InvalidDataException("Wrong layout.");
            if (n <= 65)
                BertPackedAttention.Run(null, q, k, v, kp, vp, result, heads, n, n, width, default);
            else
            {
                BertPackedAttention.Pack(k, v, kp, vp, heads, n, width, default);
                serial.Run(q, kp, vp, result, new float[n], n, n, heads, width, true, default, default);
                scheduler.Execute(ct => parallel.Run(q, kp, vp, other, new float[n], n, n, heads, width, true, default, ct));
                if (!other.AsSpan().SequenceEqual(result)) throw new InvalidDataException("Parallel window mismatch.");
            }
            // CLS-only inference must also match the observed full layer bit for bit.
            int keys = Math.Min(n, 65), live = keys * heads * width;
            var first = new float[heads * width];
            for (int h = 0; h < heads; h++)
                q.AsSpan(h * n * width, width).CopyTo(first.AsSpan(h * width));
            var cls = new float[first.Length];
            BertPackedAttention.Run(null, first, k.AsSpan(0, live), v.AsSpan(0, live),
                kp.AsSpan(0, live), vp.AsSpan(0, live), cls, heads, 1, keys, width, default);
            for (int h = 0; h < heads; h++)
                if (!cls.AsSpan(h * width, width).SequenceEqual(result.AsSpan(h * n * width, width)))
                    throw new InvalidDataException($"CLS mismatch at {n}/{h}.");

            var sums = new double[width];
            for (int h = 0; h < heads; h++)
            for (int row = 0; row < n; row++)
            {
                Array.Clear(sums);
                double denominator = 0;
                int offset = (h * n + row) * width;
                for (int j = 0; j < n; j++)
                {
                    if (Math.Abs(j - row) > 64) continue;
                    int key = (j * heads + h) * width;
                    double dot = 0;
                    for (int d = 0; d < width; d++) dot += (double)q[offset + d] * k[key + d];
                    double score = Math.Exp(dot / Math.Sqrt(width));
                    denominator += score;
                    for (int d = 0; d < width; d++) sums[d] += score * v[key + d];
                }
                for (int d = 0; d < width; d++)
                    if (!(Math.Abs(sums[d] / denominator - result[offset + d]) <= 2e-6))
                        throw new InvalidDataException($"Granite window mismatch at {n}/{h}/{row}/{d}.");
            }
        }
        Console.WriteLine("PASS Granite window, 18 lengths, double precision reference.");
    }
}
