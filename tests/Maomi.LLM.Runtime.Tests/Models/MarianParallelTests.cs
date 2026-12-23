using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Models.Translation.Marian;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class MarianParallelTests
{
    internal static void Run(TestContext context)
    {
        using var scheduler = new CpuScheduler(2, 0);
        foreach (var cpu in new[] { CpuKernelDispatch.Prepare(), CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }) })
        {
            if (cpu.Mode != CpuKernelMode.Avx2) return;
            var projection = new MarianParallelProjection(scheduler, 2, cpu);
            var random = new Random(20261223);
            foreach (var encoding in new[] { WeightEncoding.F32, WeightEncoding.F16, WeightEncoding.Q8_0 })
            {
                const int width = 512, columns = 2051;
                int rows = encoding == WeightEncoding.F32 ? 3 : 1;
                int bytes = encoding switch { WeightEncoding.F32 => 2048, WeightEncoding.F16 => 1024, _ => 544 };
                var weights = new byte[columns * bytes];
                random.NextBytes(weights);
                if (encoding == WeightEncoding.F32)
                {
                    foreach (ref float f in MemoryMarshal.Cast<byte, float>(weights)) f = random.NextSingle() - .5f;
                }
                else
                {
                    int step = encoding == WeightEncoding.F16 ? 2 : 34;
                    for (int i = 0; i < weights.Length; i += step)
                        BitConverter.TryWriteBytes(weights.AsSpan(i), (Half)(random.NextSingle() - .5f));
                }
                var input = Enumerable.Range(0, rows * width).Select(_ => random.NextSingle() - .5f).ToArray();
                var expected = new float[rows * columns];
                var output = Enumerable.Repeat(float.NaN, expected.Length + 2).ToArray();
                AssertEx.True(MappedLinear.TryEncoded(cpu, encoding, weights, input, expected, rows));
                bool Run(CancellationToken ct) => projection.TryProject(encoding, weights, input,
                    output.AsSpan(1, expected.Length), rows, bytes, ct);
                scheduler.Execute(ct =>
                {
                    AssertEx.Throws<OperationCanceledException>(() => Run(new(true)));
                    AssertEx.True(Run(ct));
                });
                AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(
                    MemoryMarshal.AsBytes(output.AsSpan(1, expected.Length))));
                AssertEx.True(float.IsNaN(output[0]) && float.IsNaN(output[^1]));
                AssertEx.Equal(0, scheduler.ActiveCompute);
            }
        }
    }

    internal static void Vocabulary(TestContext context)
    {
        var batch = new MarianVocabularyBatch();
        float[] hidden = new float[512];
        using var first = batch.Open();
        AssertEx.True(!first.TrySubmit(hidden));
        using var cancelled = batch.Open();
        using var second = batch.Open();
        hidden[0] = 11;
        AssertEx.True(first.TrySubmit(hidden));
        AssertEx.True(cancelled.TrySubmit(hidden));
        cancelled.Dispose();
        hidden[0] = 22;
        AssertEx.True(second.TrySubmit(hidden));
        AssertEx.True(batch.TryJoin(first) && batch.TryJoin(second));
        AssertEx.Equal(2, batch.Rows);
        AssertEx.Equal(11f, batch.Inputs[0]);
        AssertEx.Equal(22f, batch.Inputs[512]);
        batch.Leave(false);
        AssertEx.Equal(MarianVocabularyBatch.Pending, first.Result);
        batch.Leave(true);
        AssertEx.Equal(MarianVocabularyBatch.RetryIndividually, first.Result);
        AssertEx.Equal(MarianVocabularyBatch.RetryIndividually, second.Result);

        AssertEx.True(first.TrySubmit(hidden) && second.TrySubmit(hidden));
        AssertEx.True(batch.TryJoin(first));
        second.Dispose();
        using var replacement = batch.Open();
        AssertEx.True(replacement.TrySubmit(hidden));
        Fill(batch);
        batch.Leave(true);
        AssertEx.Equal(3, first.Result);
        AssertEx.Equal(MarianVocabularyBatch.Pending, replacement.Result);
        AssertEx.True(batch.TryJoin(replacement));
        AssertEx.Equal(1, batch.Rows);
        Fill(batch);
        batch.Leave(true);
        AssertEx.Equal(3, replacement.Result);

        var many = Enumerable.Range(0, MarianVocabularyBatch.Capacity + 1).Select(_ => batch.Open()).ToArray();
        foreach (var item in many[..^1]) AssertEx.True(item.TrySubmit(hidden));
        AssertEx.True(!many[^1].TrySubmit(hidden));
        AssertEx.True(batch.TryJoin(many[0]));
        Fill(batch);
        batch.Leave(true);
        AssertEx.Equal(64999, many[1].Result);
        foreach (var item in many) item.Dispose();

        static void Fill(MarianVocabularyBatch batch)
        {
            for (int col = batch.ClaimColumn(); col < MarianVocabularyBatch.Columns; col = batch.ClaimColumn())
            {
                int width = Math.Min(MarianVocabularyBatch.Chunk, MarianVocabularyBatch.Columns - col);
                var tile = batch.Tile(col, width);
                tile.Fill(-10);
                if (col == 0) tile[3] = 2;
                if (col == MarianVocabularyBatch.Chunk) tile[0] = 2;
                if (col + width == MarianVocabularyBatch.Columns)
                {
                    tile[width - 1] = 100;
                    if (batch.Rows > 1) tile[2 * width - 2] = 3;
                }
            }
        }
    }
}
