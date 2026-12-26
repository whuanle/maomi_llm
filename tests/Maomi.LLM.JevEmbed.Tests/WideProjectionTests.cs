using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class WideProjectionTests
{
    internal static void Run()
    {
        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true, Fma = FmaMode.Required });
        using var scheduler = new CpuScheduler(4, 0);
        var projection = new JevEmbedProjection(scheduler, cpu);
        var baseline = CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Required });
        Program.Require(cpu.UsesFp32Fma && !baseline.UsesFp32Fma, "FP32 must require explicit opt-in.");
        var old = new JevEmbedProjection(scheduler, baseline);
        var rng = new Random(173);
        float[] Fill(int n)
        {
            var values = new float[n];
            for (int i = 0; i < n; i++) values[i] = rng.NextSingle() - .5f;
            return values;
        }
        const int columns = 80;
        foreach (int width in new[] { 2048, 3072, 4864 })
        {
            float[] w = Fill(columns * width), packed = new float[w.Length];
            PackedProjection.Pack(w, packed, width, default);
            foreach (int rows in new[] { 127, 128, 129, 130, 131, 132, 133, 393 })
            {
                float[] x = Fill(rows * width), y = new float[rows * columns], expected = new float[y.Length];
                if (width >= 3072 && rows >= 128)
                    PackedProjection.Project(packed, x, expected, rows, width, columns, default);
                else
                    scheduler.Execute(ct => old.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, expected,
                        rows, width, columns, false, ct));
                scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, y,
                    rows, width, columns, false, ct));
                Program.Require(y.AsSpan().SequenceEqual(expected), $"Tiled projection order differs at {rows}x{width}.");
                if (width >= 3072 && rows == 393)
                {
                    EmbeddingProjection.Project(baseline, w, x, y, rows, width, columns, 0, columns, default);
                    scheduler.Execute(ct => old.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, expected,
                        rows, width, columns, false, ct));
                    Program.Require(y.AsSpan().SequenceEqual(expected), "FP32-disabled down projection changed.");
                }
                if (width == 3072 && rows == 393)
                {
                    scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, y,
                        rows, width, columns, false, ct, finalCausal: true));
                    Program.Require(y.AsSpan().SequenceEqual(expected), "Final Qwen3 block changed reduction order.");
                }
                Program.Require(scheduler.ActiveCompute == 0, "A projection worker is still active.");
                if (width == 2048)
                    Program.Throws<ArgumentException>(() =>
                        JevWideProjection.Project(w, x, y, rows, width, columns, columns, default));
                else
                    Program.Throws<OperationCanceledException>(() =>
                        JevWideProjection.Project(w, x, y, rows, width, columns, columns, new CancellationToken(true)));
            }
        }
        foreach (int width in new[] { 896, 1024 })
        foreach (int rows in new[] { 1, 15, 128, 256, 257, 1024 })
        {
            float[] x = Fill(rows * width), w = Fill(columns * width), up = new float[rows * columns];
            float[] expected = Fill(up.Length);
            for (int i = 0; i < expected.Length; i++) expected[i] *= 240;
            var actual = expected.ToArray();
            scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, up,
                rows, width, columns, false, ct));
            JevEmbedMath.GatedSilu(expected, up, expected, default);
            scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, actual,
                rows, width, columns, true, ct));
            for (int i = 0; i < up.Length; i++)
                Program.Require(Math.Abs(actual[i] - expected[i]) <= 2e-6f * Math.Max(1, Math.Abs(expected[i])),
                    "Gated SiLU exceeded the elementwise error limit.");
        }
    }
}
