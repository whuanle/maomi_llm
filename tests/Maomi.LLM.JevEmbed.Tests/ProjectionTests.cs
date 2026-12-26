using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class ProjectionTests
{
    internal static void Run()
    {
        var random = new Random(813);
        float[] Data(int size)
        {
            var data = new float[size];
            for (int i = 0; i < size; i++) data[i] = random.NextSingle() - .5f;
            return data;
        }

        using var scheduler = new CpuScheduler(4, 0);
        foreach (var cpu in new[] { CpuKernelDispatch.Prepare(),
            CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }),
            CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }) })
        {
            var projection = new JevEmbedProjection(scheduler, cpu);
            foreach (int width in new[] { 896, 1024, 2048, 3072, 4864 })
            {
                const int columns = 32;
                var w = Data(columns * width);
                var x = Data(width);
                var expected = new float[columns];
                var actual = new float[columns];
                EmbeddingProjection.Project(cpu, w, x, expected, 1, width, columns, 0, columns, default);
                scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()),
                    x, actual, 1, width, columns, false, ct));
                Program.Require(expected.AsSpan().SequenceEqual(actual), $"Last-row projection mismatch at width {width}.");
            }
            foreach (int width in new[] { 896, 1024 })
            foreach (int rows in new[] { 1, 11, 12, 256, 257, 1024 })
            {
                const int columns = 64;
                var w = Data(columns * width);
                var x = Data(rows * width);
                var up = new float[rows * columns];
                var expected = Data(up.Length);
                var actual = expected.ToArray();
                EmbeddingProjection.Project(cpu, w, x, up, rows, width, columns, 0, columns, default);
                JevEmbedMath.GatedSilu(expected, up, expected, default);
                scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()),
                    x, actual, rows, width, columns, true, ct));
                Program.Require(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(
                    MemoryMarshal.AsBytes(actual.AsSpan())), $"Folded SiLU mismatch at {rows}x{width}.");
                Program.Require(scheduler.ActiveCompute == 0, "Projection worker still active.");
            }
        }
    }
}
