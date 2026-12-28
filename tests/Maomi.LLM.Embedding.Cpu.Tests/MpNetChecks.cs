using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;

internal static class MpNetChecks
{
    internal static void Run()
    {
        if (!PackedProjection.Supported(CpuKernelDispatch.Prepare())) return;
        const int heads = 12, width = 64, max = 384;
        using var scheduler = new CpuScheduler(4);
        var parallel = new BertPackedAttention(scheduler, 4, queue: null);
        var rng = new Random(774);
        float[] RandomValues(int count) =>
            Enumerable.Range(0, count).Select(_ => 2 * rng.NextSingle() - 1).ToArray();
        var weights = RandomValues(32 * heads);
        var table = EncoderAttention.ExpandBias(weights, heads, max);
        foreach (int n in new[] { 7, 8, 9, 15, 16, 17, 31, 32, 33, 383, 384 })
        {
            int size = heads * n * width;
            var q = RandomValues(size);
            var k = RandomValues(size);
            var v = RandomValues(size);
            var result = new float[size];
            var other = new float[size];
            var kp = new float[size];
            var vp = new float[size];
            BertPackedAttention.Run(null, q, k, v, kp, vp, result, heads, n, n, width, default, table);
            scheduler.Execute(ct => BertPackedAttention.Run(parallel, q, k, v, kp, vp, other, heads, n, n, width, ct, table));
            if (!other.AsSpan().SequenceEqual(result)) throw new InvalidDataException("Parallel MPNet drift.");

            // Independent double-precision oracle, with asymmetric weights and no padded keys.
            var sums = new double[width];
            for (int h = 0; h < heads; h++)
            for (int i = 0; i < n; i++)
            {
                Array.Clear(sums);
                double denominator = 0;
                int offset = (h * n + i) * width;
                for (int j = 0; j < n; j++)
                {
                    int key = (j * heads + h) * width;
                    int d = Math.Abs(j - i);
                    int bucket = d < 8 ? d : Math.Min(15, 8 + (int)(2 * Math.Log2(d / 8.0)));
                    if (j > i) bucket += 16;
                    double dot = 0;
                    for (int t = 0; t < width; t++) dot += (double)q[offset + t] * k[key + t];
                    double score = Math.Exp(dot / 8 + weights[bucket * heads + h]);
                    denominator += score;
                    for (int t = 0; t < width; t++) sums[t] += score * v[key + t];
                }
                for (int t = 0; t < width; t++)
                    if (!(Math.Abs(result[offset + t] - sums[t] / denominator) <= 2e-6))
                        throw new InvalidDataException($"MPNet bias or mask mismatch at {n}/{h}/{i}/{t}.");
            }
            try
            {
                BertPackedAttention.Run(null, q, k, v, kp, vp, result, heads, n, n, width, default, new float[heads * (2 * n - 3)]);
                throw new InvalidDataException("Accepted a short MPNet bias table.");
            }
            catch (ArgumentException) { }
        }
        Console.WriteLine("PASS MPNet relative attention, 11 lengths, serial and scheduled.");
    }
}
