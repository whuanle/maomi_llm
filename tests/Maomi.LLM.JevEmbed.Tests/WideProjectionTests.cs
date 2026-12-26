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
            int[] rowCounts = [127, 128, 129, 130, 131, 132, 133, 393];
            // Narrow projections switch at 512 rows. Three 192-row blocks
            // leave zero, one or two rows at 576..578, including strided workers.
            if (width is 896 or 1024)
                rowCounts = [.. rowCounts, 511, 512, 575, 576, 577, 578, 1024];
            foreach (int rows in rowCounts)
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
                if (width is 896 or 1024 && rows is >= 127 and <= 129)
                    CheckWeightAlignment(projection, w, x, expected, rows, width, columns);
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
        foreach (int width in new[] { 3072, 4864 })
            CheckRowBlocks(width, Fill(1024 * width), Fill(48 * width));
    }

    private static void CheckRowBlocks(int width, float[] input, float[] weights)
    {
        // One independent packed reference per width. Every case uses the same
        // prefix of rows and columns, including both sides of the 640-row cutoff.
        const int columns = 48, maxRows = 1024, padding = 19;
        var packed = new float[weights.Length];
        var reference = new float[maxRows * columns];
        PackedProjection.Pack(weights, packed, width, default);
        PackedProjection.Project(packed, input, reference, maxRows, width, columns, default);
        var actual = new float[(maxRows + 2) * (columns + padding)];
        var expected = new float[actual.Length];
        foreach (var (rows, count) in new[]
        {
            // No full tile, then one full tile with every possible tail.
            (1, 16), (2, 16), (3, 16), (4, 16), (5, 16), (6, 16),
            (7, 16), (8, 16), (9, 16), (10, 16), (11, 16),
            (128, 32), (255, 32), (382, 32), (509, 32), (511, 32),
            (639, 32), (640, 16), (640, 32), (641, 32),
            (767, 32), (768, 32),
            // The last 384-row block has 1..5 rows or 7..11 rows. Only the
            // latter can borrow rows from a complete tile in the same block.
            (769, 48), (770, 32), (771, 32), (772, 32), (773, 32),
            (775, 32), (776, 32), (777, 32), (778, 32), (779, 48),
            (1024, 32)
        })
        {
            // Exercise tight strides with and without a tail. Padded cases
            // also guard both adjacent column ranges on every row.
            bool tight = rows is 509 or 768 or 779;
            int stride = tight ? count : count + padding;
            int start = stride + (tight ? 0 : 16);
            int length = (rows - 1) * stride + count;
            Array.Fill(actual, -987f);
            Array.Fill(expected, -987f);
            void Project(int size, CancellationToken token) => JevWideProjection.Project(
                weights.AsSpan(0, count * width), input.AsSpan(0, rows * width),
                actual.AsSpan(start, size), rows, width, stride, count, token);
            Program.Throws<ArgumentException>(() => Project(length - 1, default));
            Program.Throws<OperationCanceledException>(() => Project(length, new CancellationToken(true)));
            Program.Require(SameBits(actual, expected), "Rejected row-block projection wrote output.");
            for (int r = 0; r < rows; r++)
                reference.AsSpan(r * columns, count).CopyTo(expected.AsSpan(start + r * stride));
            Project(length, default);
            Program.Require(SameBits(actual, expected),
                $"Row-block projection or guard changed at {rows}x{width}x{count}, stride={stride}.");
        }
    }

    private static void CheckWeightAlignment(JevEmbedProjection projection, float[] weights, float[] input,
        float[] expected, int rows, int width, int stride)
    {
        // The first 16 columns exercise four JevPanel calls with the original dot reference.
        const int count = 16;
        int bytes = count * width * sizeof(float);
        var storage = GC.AllocateUninitializedArray<byte>(bytes + 63, pinned: true);
        int origin = (int)(Marshal.UnsafeAddrOfPinnedArrayElement(storage, 0) & 63);
        var actual = new float[rows * count];
        var reference = new float[actual.Length];
        for (int r = 0; r < rows; r++)
            expected.AsSpan(r * stride, count).CopyTo(reference.AsSpan(r * count));

        // SiLU(128) is exactly 128 in FP32, preserving a bitwise reference for folding.
        var folded = reference.Select(value => value * 128f).ToArray();
        // Aligned control and the two observed Safetensors offsets within a cache line.
        foreach (int mod in new[] { 0, 8, 24 })
        {
            int start = (mod - origin) & 63;
            Program.Require((Marshal.UnsafeAddrOfPinnedArrayElement(storage, start) & 63) == mod,
                "Incorrect test weight alignment.");
            MemoryMarshal.AsBytes(weights.AsSpan(0, count * width)).CopyTo(storage.AsSpan(start, bytes));
            foreach (bool fold in new[] { false, true })
            {
                void Project(CancellationToken token) => projection.Project(storage.AsSpan(start, bytes), input,
                    actual, rows, width, count, fold, token);
                Array.Fill(actual, 128f);
                Program.Throws<OperationCanceledException>(() => Project(new CancellationToken(true)));
                Program.Require(actual.All(value => value == 128f), "Cancelled projection changed the destination.");
                Project(default);
                Program.Require(SameBits(actual, fold ? folded : reference),
                    $"Projection differs at {rows}x{width}, fold={fold}, address mod 64={mod}.");
            }
        }
    }

    private static bool SameBits(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected) =>
        MemoryMarshal.AsBytes(actual).SequenceEqual(MemoryMarshal.AsBytes(expected));
}
