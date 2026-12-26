using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models;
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
        foreach (int width in new[] { 896, 1024, 2048, 3072, 4864 })
        {
            float[] w = Fill(columns * width), packed = new float[w.Length];
            PackedProjection.Pack(w, packed, width, default);
            foreach (int rows in new[] { 127, 128, 129, 130, 131, 132, 133, 393 })
            {
                float[] x = Fill(rows * width), y = new float[rows * columns], expected = new float[y.Length];
                if (rows >= 128 && width >= 2048)
                    PackedProjection.Project(packed, x, expected, rows, width, columns, default);
                else
                    EmbeddingProjection.Project(baseline, w, x, expected, rows, width, columns, 0, columns, default);
                scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, y,
                    rows, width, columns, false, ct));
                Program.Require(SameBits(y, expected), $"Tiled projection order differs at {rows}x{width}.");
                // Without a scheduler lease there are no helper permits.
                Array.Fill(y, float.NaN);
                projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, y, rows, width, columns, false, default);
                Program.Require(SameBits(y, expected), $"Serial projection differs at {rows}x{width}.");
                if (width == 896 && rows is >= 127 and <= 130)
                {
                    const int col = 7, stride = 13;
                    var dst = new float[rows * stride];
                    Array.Fill(dst, -987f);
                    var reference = dst.ToArray();
                    for (int r = 0; r < rows; r++)
                        expected.AsSpan(r * columns + col, 4).CopyTo(reference.AsSpan(r * stride + col));
                    bool Project(CancellationToken token) => JevPanel.TryProject(cpu, w.AsSpan(col * width, 4 * width),
                        x, dst.AsSpan(col, (rows - 1) * stride + 4), rows, stride, token);
                    Program.Throws<OperationCanceledException>(() => Project(new CancellationToken(true)));
                    Program.Require(dst.All(v => v == -987f), "Cancelled projection wrote output.");
                    Program.Require(Project(default) && SameBits(dst, reference), $"Incorrect KaLM panel at {rows} rows.");
                }
                if (rows == 393)
                {
                    EmbeddingProjection.Project(baseline, w, x, expected, rows, width, columns, 0, columns, default);
                    scheduler.Execute(ct => old.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, y,
                        rows, width, columns, false, ct));
                    Program.Require(y.AsSpan().SequenceEqual(expected), "FP32-disabled projection changed.");
                    Array.Fill(y, float.NaN);
                    scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, y,
                        rows, width, columns, false, ct, finalCausal: true));
                    Program.Require(y.AsSpan().SequenceEqual(expected), "Final Qwen3 block changed reduction order.");
                }
                Program.Require(scheduler.ActiveCompute == 0, "A projection worker is still active.");
                Program.Throws<OperationCanceledException>(() =>
                    JevWideProjection.Project(w, x, y, rows, width, columns, columns, new CancellationToken(true)));
                // 128..131 leave 2..5 rows after six-row tiles. Exercise both exact
                // 512-wide input blocks and a final 256-wide block with a padded stride.
                if (rows is >= 128 and <= 131 && width is 2048 or 4864)
                {
                    const int start = 32, count = 32, stride = columns + 3;
                    var padded = new float[rows * stride];
                    Array.Fill(padded, -987f);
                    var reference = padded.ToArray();
                    for (int r = 0; r < rows; r++)
                        expected.AsSpan(r * columns + start, count).CopyTo(reference.AsSpan(r * stride + start));
                    JevWideProjection.Project(w.AsSpan(start * width, count * width), x,
                        padded.AsSpan(start, (rows - 1) * stride + count), rows, width, stride, count, default);
                    Program.Require(SameBits(padded, reference),
                        $"Padded worker projection changed values or adjacent columns at {rows}x{width}.");
                }
                if (rows == 133)
                {
                    // A worker updates only its own 16-column slice, including the last row.
                    PackedProjection.Project(packed, x, expected, rows, width, columns, default);
                    Array.Fill(y, -987f);
                    JevWideProjection.Project(w.AsSpan(16 * width, 16 * width), x, y.AsSpan(16),
                        rows, width, columns, 16, default);
                    for (int i = 0; i < y.Length; i++)
                        Program.Require(y[i] == (i % columns is >= 16 and < 32 ? expected[i] : -987f),
                            "Projection crossed a worker boundary or skipped a tail row.");
                    Program.Throws<ArgumentException>(() =>
                        JevWideProjection.Project(w, x, y.AsSpan(1), rows, width, columns, columns, default));
                }
            }
        }
        Program.Throws<ArgumentException>(() =>
            JevWideProjection.Project(new float[16 * 512], new float[512], new float[16], 1, 512, 16, 16, default));
        // The Qwen3 gate shares its 1024 input width with Q/K/V. Make the
        // distinction before the scheduler slices the output among workers.
        foreach (int outputs in new[] { 1024, 2048, 3072 })
        {
            const int rows = 129, width = 1024;
            var x = Fill(rows * width);
            var w = Fill(outputs * width);
            float[] expected = new float[rows * outputs], actual = new float[expected.Length];
            if (outputs == 3072)
            {
                var packed = new float[w.Length];
                PackedProjection.Pack(w, packed, width, default);
                PackedProjection.Project(packed, x, expected, rows, width, outputs, default);
            }
            else
                EmbeddingProjection.Project(baseline, w, x, expected, rows, width, outputs, 0, outputs, default);
            scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, actual,
                rows, width, outputs, false, ct));
            Program.Require(SameBits(actual, expected), $"Qwen3 reduction changed at 1024x{outputs}.");
        }
        // SiLU(128) rounds to exactly 128. Check the last panel of each real
        // folded up projection, including one- and two-row tails of the dot loop.
        foreach (var (width, outputs, rows) in new[] { (896, 4864, 128), (1024, 3072, 130) })
        {
            const int panel = 16;
            var x = Fill(rows * width);
            var w = Fill(outputs * width);
            var up = new float[rows * panel];
            var actual = new float[rows * outputs];
            EmbeddingProjection.Project(baseline, w.AsSpan((outputs - panel) * width), x, up,
                rows, width, panel, 0, panel, default);
            for (int i = 0; i < up.Length; i++) up[i] *= 128f;
            Array.Fill(actual, 128f);
            scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, actual,
                rows, width, outputs, true, ct));
            for (int r = 0; r < rows; r++)
                Program.Require(SameBits(actual.AsSpan((r + 1) * outputs - panel, panel), up.AsSpan(r * panel, panel)),
                    $"Folded {width}x{outputs} up projection changed reduction order at row {r}.");
        }
        foreach (int width in new[] { 896, 1024 })
        foreach (int rows in new[] { 1, 15, 127, 128, 191, 192, 193, 256, 257, 384, 385, 1024 })
        {
            float[] x = Fill(rows * width), w = Fill(columns * width), up = new float[rows * columns];
            float[] gate = Fill(up.Length);
            for (int i = 0; i < gate.Length; i++) gate[i] *= 240;
            var actual = gate.ToArray();
            // The folded up projection retains the original lane reduction even
            // when a separate, non-folded call would select the tiled kernel.
            var expected = new float[gate.Length];
            EmbeddingProjection.Project(baseline, w, x, up, rows, width, columns, 0, columns, default);
            JevEmbedMath.GatedSilu(gate, up, expected, default);
            scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, actual,
                rows, width, columns, true, ct));
            for (int i = 0; i < up.Length; i++)
                Program.Require(Math.Abs(actual[i] - expected[i]) <= 2e-6f * Math.Max(1, Math.Abs(expected[i])),
                    "Gated SiLU exceeded the elementwise error limit.");
            var serial = gate.ToArray();
            projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, serial, rows, width, columns, true, default);
            Program.Require(serial.AsSpan().SequenceEqual(actual), "Gated SiLU changed with worker count.");
            if (rows == 385)
            {
                gate.CopyTo(actual, 0);
                scheduler.Execute(ct => old.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, actual,
                    rows, width, columns, true, ct));
                Program.Require(actual.AsSpan().SequenceEqual(expected), "FP32-disabled gated projection changed.");
                gate.CopyTo(actual, 0);
                scheduler.Execute(ct => projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, actual,
                    rows, width, columns, true, ct, finalCausal: true));
                var last = gate[^columns..];
                projection.Project(MemoryMarshal.AsBytes(w.AsSpan()), x.AsSpan(x.Length - width), last,
                    1, width, columns, true, default);
                Program.Require(actual.AsSpan(actual.Length - columns).SequenceEqual(last),
                    "Final gated projection differs from the last-row call.");
            }
            Program.Require(scheduler.ActiveCompute == 0, "Gated projection leaked CPU permits.");
        }
    }

    private static bool SameBits(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected) =>
        MemoryMarshal.AsBytes(actual).SequenceEqual(MemoryMarshal.AsBytes(expected));
}
