using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Translation;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class Bf16TranslationTests
{
    internal static void Project(TestContext _)
    {
        var rng = new Random(841);
        var cpu = CpuKernelDispatch.Prepare();
        // Reuse the largest case instead of allocating large arrays between
        // zero-allocation measurements. Each slice is filled from the same RNG.
        const int columns = 8;
        var weightBuffer = new byte[6144 * columns * sizeof(ushort)];
        var inputBuffer = new float[6144 * 513];
        foreach (int rows in new[] { 1, 2, 3, 4, 5, 26, 27, 28, 29, 30, 37, 59, 60, 61, 64, 65,
            89, 90, 91, 92, 103, 150, 151, 512, 513 })
        foreach (int width in new[] { 1536, 2048, 6144 })
        {
            var weights = weightBuffer.AsSpan(0, width * columns * sizeof(ushort));
            var bits = MemoryMarshal.Cast<byte, ushort>(weights);
            for (int i = 0; i < bits.Length; i++)
                bits[i] = (ushort)(BitConverter.SingleToUInt32Bits(rng.NextSingle() - .5f) >> 16);
            var input = inputBuffer.AsSpan(0, width * rows);
            for (int i = 0; i < input.Length; i++) input[i] = rng.NextSingle() - .5f;
            var expected = new float[columns * rows];
            var actual = new float[columns * rows];
            foreach (bool segmented in new[] { false, true })
            {
                Array.Fill(actual, float.NaN);
                bool used = Bf16Projection.TryProject(cpu, weights, input, actual, rows, segmented, default);
                AssertEx.Equal(cpu.UsesFma, used);
                if (!used) { AssertEx.True(actual.All(float.IsNaN)); continue; }
                AssertEx.True(MappedLinear.TryBFloat16(cpu, weights, input, expected, rows, segmented));
                Same(expected, actual);
                long start = GC.GetAllocatedBytesForCurrentThread();
                Bf16Projection.TryProject(cpu, weights, input, actual, rows, segmented, default);
                AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - start);
            }
        }

        var w = new byte[4 * 2048 * 2];
        var x = new float[2048];
        var y = new float[4];
        Array.Fill(y, 11);
        foreach (var options in new[] { new CpuKernelOptions { Mode = CpuKernelMode.Scalar }, new() { Fma = FmaMode.Disabled } })
            AssertEx.True(!Bf16Projection.TryProject(CpuKernelDispatch.Prepare(options), w, x, y, 1, true, default));
        AssertEx.True(!Bf16Projection.TryProject(cpu, w, x, y.AsSpan(1), 1, false, default));
        AssertEx.True(!Bf16Projection.TryProject(cpu, w, x.AsSpan(1), y, 1, false, default));
        AssertEx.True(y.All(t => t == 11));
        if (!cpu.UsesFma) return;
        AssertEx.Throws<ArgumentException>(() => Bf16Projection.TryProject(cpu, w.AsSpan(1), x, y, 1, true, default));
        AssertEx.Throws<ArgumentException>(() => Bf16Projection.TryProject(cpu, w, x, x.AsSpan(0, 4), 1, false, default));
        AssertEx.Throws<ArgumentException>(() => Bf16Projection.TryProject(cpu, w, x, MemoryMarshal.Cast<byte, float>(w.AsSpan())[..4], 1, true, default));
        AssertEx.Throws<OperationCanceledException>(() => Bf16Projection.TryProject(cpu, w, x, y, 1, true, new(true)));
        AssertEx.True(y.All(t => t == 11));
        var pair = Enumerable.Repeat(11f, 8).ToArray();
        AssertEx.Throws<OperationCanceledException>(() => Bf16Projection.TryProject(cpu, w, new float[4096], pair, 2, false, new(true)));
        AssertEx.True(pair.All(t => t == 11));
        var block = Enumerable.Repeat(11f, 91 * 4).ToArray();
        AssertEx.Throws<OperationCanceledException>(() => Bf16Projection.TryProject(cpu, w, new float[91 * 2048], block, 91, true, new(true)));
        AssertEx.True(block.All(t => t == 11));
    }

    internal static void State(TestContext _)
    {
        var rng = new Random(532);
        var cpu = CpuKernelDispatch.Prepare();
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        foreach (int count in new[] { 1, 7, 37, 63, 64, 128 })
        foreach (bool rounded in new[] { false, true })
        {
            var weights = Enumerable.Range(0, count).Select(_ => rng.NextSingle() - .5f).ToArray();
            var values = Enumerable.Range(0, count * 128).Select(_ => rng.NextSingle() - .5f).ToArray();
            float[] expected = new float[128], actual = new float[128];
            for (int d = 0; d < 128; d++)
            {
                double sum = 0;
                for (int j = 0; j < count; j++)
                {
                    if (rounded) sum += weights[j] * values[j * 128 + d];
                    else sum += (double)weights[j] * values[j * 128 + d];
                }
                expected[d] = (float)sum;
            }
            IndexTranslateRows.Reduce(scalar, weights, values, actual, rounded);
            Same(expected, actual);
            Array.Fill(actual, float.NaN);
            IndexTranslateRows.Reduce(cpu, weights, values, actual, rounded);
            Same(expected, actual);
            AssertEx.Throws<ArgumentException>(() => IndexTranslateRows.Reduce(cpu, weights, values, values.AsSpan(0, 128)));
        }
    }

    private static void Same(float[] expected, float[] actual) =>
        AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));
}
