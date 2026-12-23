using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Tests.Kernels;

internal static class CompactPointwiseTests
{
    internal static void Gates(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        if (!cpu.UsesFp32Fma) return;
        var random = new Random(9841);
        float[] Values(int n) => Enumerable.Range(0, n).Select(_ => random.NextSingle() - .5f).ToArray();
        foreach (var (k, n) in new[] { (240, 60), (60, 240), (480, 120), (120, 480), (21, 17) })
        {
            var weights = Values(k * n);
            var bias = Values(n);
            var x = Values(k + 1);
            var y = new float[n + 2];
            y[0] = y[^1] = 123;
            var gate = Squeeze.Packing.Pack(weights, k, bias, default);
            gate.Run(x.AsSpan(1), y.AsSpan(1, n), default);
            for (int i = 0; i < n; i++)
            {
                double sum = bias[i];
                for (int j = 0; j < k; j++) sum += (double)x[j + 1] * weights[i * k + j];
                AssertEx.True(BitConverter.SingleToInt32Bits((float)sum) == BitConverter.SingleToInt32Bits(y[i + 1]));
            }
            AssertEx.True(y[0] == 123 && y[^1] == 123);
            AssertEx.Throws<OperationCanceledException>(() => gate.Run(x.AsSpan(1), y.AsSpan(1, n), new CancellationToken(true)));
            AssertEx.Throws<ArgumentException>(() => gate.Run(x, y, default));
        }
    }

    internal static void Exact(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        if (!cpu.UsesFp32Fma) return;
        var random = new Random(812);
        foreach (var (channels, outputs) in new[] { (64, 128), (128, 240), (240, 240), (240, 480), (480, 480) })
        {
            float[] Numbers(int size) => Enumerable.Range(0, size)
                .Select(_ => random.NextSingle() - .5f).ToArray();
            var kernel = PackedConvolution.Pack(Numbers(channels * outputs), channels, outputs, 1, false);
            var bias = Numbers(outputs);
            foreach (int pixels in new[] { 1, 5, 6, 7, 121, 240, 481 })
            {
                var x = Numbers(pixels * channels + 2);
                var reference = new float[pixels * outputs];
                var output = new float[reference.Length + 2];
                output[0] = output[^1] = 123;
                var input = x.AsSpan(1, channels * pixels);
                for (int i = 1; i < pixels; i++)
                    if (i % 13 != 0 || i == pixels - 1)
                        input.Slice((i - 1) * channels, channels).CopyTo(input[(i * channels)..]);
                if (pixels > 6) input[6 * channels - 1] += 1; // Same first lane, distinct last lane.
                var original = input.ToArray();
                kernel.Run(cpu, input, bias, reference, 1, pixels, 1, 1);
                CompactPointwise.Run(cpu, kernel, input, bias, output.AsSpan(1, reference.Length), channels, default);
                AssertEx.True(MemoryMarshal.AsBytes(reference.AsSpan()).SequenceEqual(
                    MemoryMarshal.AsBytes(output.AsSpan(1, reference.Length))));
                AssertEx.True(output[0] == 123 && output[^1] == 123);
                var activation = new ClippedSwish(.5f, 3, 0, 6, 6, .91f, -.01f);
                activation.Run(reference, reference, default);
                var destination = output.AsSpan(1, reference.Length);
                CompactPointwise.Run(cpu, kernel, original, bias, destination, channels, default, activation, destination);
                AssertEx.True(MemoryMarshal.AsBytes(reference.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(destination)));
                AssertEx.True(output[0] == 123 && output[^1] == 123);
            }
            var single = Numbers(channels);
            AssertEx.Throws<OperationCanceledException>(() => CompactPointwise.Run(cpu, kernel,
                single, bias, new float[outputs], channels, new CancellationToken(true)));
            AssertEx.Throws<ArgumentException>(() => CompactPointwise.Run(cpu, kernel,
                single, bias, single, channels, default));
        }
    }
}
