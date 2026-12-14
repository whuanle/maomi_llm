using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models;
using Maomi.LLM.Runtime.Models.Jev.JevOS;

namespace Maomi.LLM.JevOS.Tests;

internal static class MultiRowTests
{
    internal static void Run()
    {
        var cpu = CpuKernelDispatch.Prepare();
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        var random = new Random(68);
        float[] Values(int n)
        {
            var values = new float[n];
            for (int i = 0; i < n; i++) values[i] = random.NextSingle() - .5f;
            return values;
        }

        static void Equal(float[] expected, float[] actual, string name)
        {
            if (!MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
                throw new InvalidDataException(name);
        }

        if (JevPanel.TryProject(scalar, new float[6144], new float[3072], new float[8], 2, 4, default))
            throw new InvalidDataException("Scalar dispatch.");
        if (!Avx2.IsSupported) return;
        var separate = CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled });
        if (JevPanel.TryProject(separate, new float[6144], new float[3072], new float[8], 2, 4, default))
            throw new InvalidDataException("Non-FMA dispatch.");

        int panels = 0;
        if (cpu.UsesFma)
        foreach (int width in new[] { 896, 1024, 1536, 2048, 3072, 4608, 4864 })
        {
            var weights = Values(4 * width);
            const int stride = 19;
            foreach (int rows in new[] { 2, 3, 4, 5, 6, 7, 26, 59, 60, 61, 62, 63, 96, 121, 512, 1024 })
            {
                var input = Values(rows * width);
                var expected = Values((rows - 1) * stride + 4);
                var actual = expected.ToArray();
                if (!MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(weights.AsSpan()), input, expected, rows, stride))
                    throw new InvalidDataException("Panel reference unavailable.");
                if (!JevPanel.TryProject(cpu, weights, input, actual, rows, stride, default))
                    throw new InvalidDataException("Missed panel.");
                Equal(expected, actual, $"Panel {rows}x{width}");
                long bytes = GC.GetAllocatedBytesForCurrentThread();
                JevPanel.TryProject(cpu, weights, input, actual, rows, stride, default);
                if (GC.GetAllocatedBytesForCurrentThread() != bytes) throw new InvalidDataException("Panel allocation.");
                panels++;
            }
            var x = Values(6 * width);
            try { JevPanel.TryProject(cpu, weights, x, x, 6, 4, default); throw new InvalidDataException("Aliasing."); }
            catch (ArgumentException) { }
            try { JevPanel.TryProject(cpu, weights, x, new float[23], 6, 4, default); throw new InvalidDataException("Short output."); }
            catch (ArgumentException) { }
            try { JevPanel.TryProject(cpu, weights, x, new float[24], 6, 4, new(true)); throw new InvalidDataException("Cancellation."); }
            catch (OperationCanceledException) { }
        }

        int cases = 0;
        foreach (var (d, causal) in new[] { (32, false), (64, false), (128, true) })
        foreach (int total in new[] { 12, 13, 14, 15, 16, 17, 26, 31, 32, 33, 95, 96, 97, 511, 512, 1023, 1024 })
        {
            var keys = Values(total * d * 2);
            var values = Values(total * d);
            var scores = new float[total];
            var packed = keys.ToArray();
            JevHeadAttention.Pack(packed, total, default, d);
            foreach (int queries in new[] { total, 12 })
            {
                var query = Values(queries * d);
                var expected = new float[queries * d];
                var result = new float[expected.Length];
                int offset = total * d;
                DenseHeadAttention.Run(cpu, query, keys.AsSpan(offset), values, expected, scores,
                    1, queries, total, d, causal, 1 / MathF.Sqrt(d), default, total - queries);
                JevHeadAttention.Run(query, packed.AsSpan(offset), values, result, scores, queries, total, default, d, causal);
                Equal(expected, result, $"Attention {queries}/{total}");
                try
                {
                    JevHeadAttention.Run(query, packed.AsSpan(offset), values, result, scores, queries, total, new(true), d, causal);
                    throw new InvalidDataException("Attention cancellation.");
                }
                catch (OperationCanceledException) { }
                cases++;
            }
        }
        Console.WriteLine($"PASS {panels} strided multi-row panels, {cases} bidirectional, causal and prefix attention cases.");
    }
}
