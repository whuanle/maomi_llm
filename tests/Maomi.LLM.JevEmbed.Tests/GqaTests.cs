using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class GqaTests
{
    internal static void Run()
    {
        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true, Fma = FmaMode.Required });
        Program.Require(cpu.UsesFp32Fma, "Packed GQA needs AVX2 and FMA.");
        using var scheduler = new CpuScheduler(4, 0);
        var rng = new Random(76435);
        float[] RandomValues(int count)
        {
            var a = new float[count];
            for (int i = 0; i < count; i++) a[i] = rng.NextSingle() * 2 - 1;
            return a;
        }

        foreach (var shape in new[] { new JevHeads(14, 2, 64, false), new JevHeads(16, 8, 128, true) })
        foreach (int n in new[] { 31, 32, 33, 35, 36, 37, 47, 48, 49, 79, 129 })
        {
            int d = shape.Width;
            var op = new JevGqaAttention(scheduler, shape);
            float[] q = RandomValues(n * shape.Count * d), k = RandomValues(n * shape.KvCount * d);
            float[] v = RandomValues(k.Length), packedK = new float[k.Length], packedV = new float[k.Length];
            float[] expected = new float[q.Length], actual = new float[q.Length], vHeads = new float[v.Length];
            JevEmbedMath.Heads(v, vHeads, n, shape.KvCount, d, false, default);
            JevHeadWork.Attention(cpu, shape, q, k, vHeads, expected, new float[n], n, n, 0, shape.Count, false, default);
            Program.Throws<OperationCanceledException>(() =>
                op.Run(q, k, v, packedK, packedV, actual, n, n, new CancellationToken(true)));
            scheduler.Execute(ct => op.Run(q, k, v, packedK, packedV, actual, n, n, ct));
            for (int i = 0; i < actual.Length; i++)
                Program.Require(MathF.Abs(actual[i] - expected[i]) <= 2e-6f, "GQA value mismatch.");
            Program.Require(scheduler.ActiveCompute == 0, "GQA leaked CPU permits.");
            if (!shape.Causal) continue;
            float[] last = new float[d * shape.Count], single = new float[last.Length];
            for (int h = 0; h < shape.Count; h++)
                Array.Copy(q, ((h + 1) * n - 1) * d, last, h * d, d);
            scheduler.Execute(ct => op.Run(last, k, v, packedK, packedV, single, 1, n, ct));
            for (int h = 0; h < shape.Count; h++)
                Program.Require(single.AsSpan(h * d, d).SequenceEqual(actual.AsSpan(((h + 1) * n - 1) * d, d)),
                    "GQA single final query differs from the full trace.");
            // A future value must have zero influence, even within a six-row tile.
            v.AsSpan((n - 1) * shape.KvCount * d).Fill(100);
            scheduler.Execute(ct => op.Run(q, k, v, packedK, packedV, expected, n, n, ct));
            for (int h = 0; h < shape.Count; h++)
                Program.Require(expected.AsSpan(h * n * d, (n - 1) * d).SequenceEqual(actual.AsSpan(h * n * d, (n - 1) * d)),
                    "GQA leaked a masked future token.");
        }
    }
}
