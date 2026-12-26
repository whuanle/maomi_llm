using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Translation.Marian;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class MarianF32Tests
{
    internal static void Run(TestContext context)
    {
        var cpu = CpuKernelDispatch.Prepare();
        var disabled = CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled });
        var weights = new float[512 * 2048 + 1];
        var input = new float[26 * 2048];
        var expected = new float[26 * 2048];
        var guarded = Enumerable.Repeat(float.NaN, expected.Length + 2).ToArray();

        AssertEx.True(!MarianF32.TryProject(disabled, MemoryMarshal.AsBytes(weights.AsSpan(1)),
            input.AsSpan(0, 512), guarded.AsSpan(1, 2048), 1, default));
        AssertEx.True(!MarianF32.TryProject(cpu, MemoryMarshal.AsBytes(weights.AsSpan(1)),
            input.AsSpan(0, 1024), guarded.AsSpan(1, 1024), 1, default));
        AssertEx.True(guarded.All(float.IsNaN), "Fallback must leave the destination untouched.");
        if (cpu.Mode != CpuKernelMode.Avx2 || !cpu.UsesFma) return;

        AssertEx.Throws<OperationCanceledException>(() => MarianF32.TryProject(cpu,
            MemoryMarshal.AsBytes(weights.AsSpan(1)), input.AsSpan(0, 512), guarded.AsSpan(1, 2048), 1, new(true)));
        AssertEx.Throws<ArgumentException>(() => MarianF32.TryProject(cpu,
            MemoryMarshal.AsBytes(weights.AsSpan(2)), input.AsSpan(0, 512), guarded.AsSpan(1, 2048), 1, default));
        AssertEx.Throws<ArgumentException>(() => MarianF32.TryProject(cpu,
            MemoryMarshal.AsBytes(weights.AsSpan(1)), input.AsSpan(0, 512), input.AsSpan(0, 2048), 1, default));
        AssertEx.Throws<ArgumentException>(() => MarianF32.TryProject(cpu,
            MemoryMarshal.AsBytes(weights.AsSpan(1, 4 * 512)), input.AsSpan(0, 1024), guarded, 2, 3, default));
        AssertEx.Throws<ArgumentException>(() => MarianF32.TryProject(cpu,
            MemoryMarshal.AsBytes(weights.AsSpan(1, 4 * 512)), input.AsSpan(0, 1024), guarded.AsSpan(0, 11), 2, 8, default));

        var random = new Random(20261226);
        for (int i = 0; i < weights.Length; i++) weights[i] = random.NextSingle() - .5f;
        for (int i = 0; i < input.Length; i++) input[i] = random.NextSingle() - .5f;
        weights[1] = -0f;
        weights[512] = float.Epsilon;
        // The last 489-column tile includes the otherwise unselectable padding logit.
        int tail = MarianVocabularyBatch.Columns % MarianVocabularyBatch.Chunk;
        foreach (var (width, columns) in new[] { (512, 512), (512, 2048), (2048, 512), (512, 1024), (512, tail) })
        {
            var matrix = MemoryMarshal.AsBytes(weights.AsSpan(1, width * columns));
            foreach (int rows in new[] { 1, 2, 3, 4, 8, 26 })
            {
                var source = input.AsSpan(0, rows * width);
                var reference = expected.AsSpan(0, rows * columns);
                var actual = guarded.AsSpan(1, reference.Length);
                Array.Fill(guarded, float.NaN);
                AssertEx.True(MappedLinear.TryFloat32(cpu, matrix, source, reference, rows));
                AssertEx.True(MarianF32.TryProject(cpu, matrix, source, actual, rows, default));
                AssertEx.True(MemoryMarshal.AsBytes(actual).SequenceEqual(MemoryMarshal.AsBytes(reference)),
                    $"Marian F32 projection differs for {rows} x {width} x {columns}.");
                AssertEx.True(float.IsNaN(guarded[0]) && float.IsNaN(guarded[reference.Length + 1]));
            }
        }

        // Compare entire rows including the other shards' NaN sentinels and the two outer guards.
        const int stride = 37;
        foreach (int width in new[] { 512, 2048 })
        foreach (int rows in new[] { 1, 2, 3, 5 })
        foreach (var (offset, count) in new[] { (0, 12), (12, 21), (33, 4) })
        {
            var matrix = MemoryMarshal.AsBytes(weights.AsSpan(1 + offset * width, count * width));
            var source = input.AsSpan(0, rows * width);
            var reference = expected.AsSpan(0, rows * stride + 2);
            var actual = guarded.AsSpan(0, reference.Length);
            reference.Fill(float.NaN);
            actual.Fill(float.NaN);
            int length = rows * stride - offset;
            AssertEx.True(MappedLinear.TryFloat32(cpu, matrix, source, reference.Slice(1 + offset, length), rows, stride));
            AssertEx.True(MarianF32.TryProject(cpu, matrix, source, actual.Slice(1 + offset, length), rows, stride, default));
            AssertEx.True(MemoryMarshal.AsBytes(actual).SequenceEqual(MemoryMarshal.AsBytes(reference)),
                $"Marian F32 shard differs for {rows} x {width}, offset {offset}, count {count}.");
        }
    }
}
