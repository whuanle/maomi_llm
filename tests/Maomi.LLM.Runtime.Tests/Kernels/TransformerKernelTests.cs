using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Tests.Kernels;

internal static class TransformerKernelTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("affine-bias-and-residual-double-oracles", Affine),
        new("population-layernorm-epsilon-and-constant", Norm),
        new("stable-softmax-large-logits-and-tails", Softmax),
        new("mathematical-erf-gelu-integration-oracle", Gelu),
        new("swish-double-oracle-extremes", Swish),
        new("head-major-attention-mask-causal-scale", Attention),
        new("all-masked-and-empty-key-attention", Masked),
        new("empty-axes-and-checked-products", Shapes),
        new("shape-and-scratch-errors-before-writes", InvalidShapes),
        new("every-output-and-scratch-alias-rejected", Aliases),
        new("mask-byte-alias-chunk-boundaries", MaskAliasChunks),
        new("nonfinite-inputs-rejected-before-writes", Nonfinite),
        new("guard-bytes-every-primitive", Guards),
        new("every-primitive-precancel-no-writes", Cancellation),
        new("live-attention-cancel-before-final-result", LiveCancellation),
        new("warm-kernels-zero-managed-allocation", Allocation),
    ];

    private static void Near(double expected, float actual, double tolerance = 2e-6)
    {
        AssertEx.True(double.IsFinite(expected) && float.IsFinite(actual), "Numeric assertions require finite values.");
        AssertEx.True(Math.Abs(expected - actual) <= tolerance, $"Expected {expected:R}, actual {actual:R}, tolerance {tolerance:R}.");
    }

    private static void Affine(TestContext _)
    {
        float[] input = Enumerable.Range(0, 21).Select(i => (i - 10) * .125f).ToArray();
        float[] bias = [1, -2, 3, -4, 5, -6, 7], other = Enumerable.Reverse(input).ToArray(), output = new float[21];
        TensorOps.AddBiasRows(input, bias, output, 3, 7, default);
        for (int i = 0; i < input.Length; i++) Near((double)input[i] + bias[i % 7], output[i], 0);
        TensorOps.AddResidual(input, other, output, default);
        for (int i = 0; i < input.Length; i++) Near((double)input[i] + other[i], output[i], 0);
        // Read-only operands may share all their storage.
        TensorOps.AddResidual(input, input, output, default);
        for (int i = 0; i < input.Length; i++) Near(2d * input[i], output[i], 0);
    }

    private static void Norm(TestContext _)
    {
        float[] two = new float[2];
        TransformerKernels.LayerNorm([1, 3], [1, 1], [0, 0], two, 1, 2, 0, default);
        Near(-1, two[0], 0); Near(1, two[1], 0);
        float[] input = [1, 3, -7, 1, 1.00001f, 1.00002f, 4, 4, 4], gamma = [2, -1, .5f], beta = [.25f, 2, -3], output = new float[9];
        foreach (float epsilon in new[] { 0f, 1e-12f, 1e-5f })
        {
            TransformerKernels.LayerNorm(input, gamma, beta, output, 3, 3, epsilon, default);
            for (int row = 0; row < 3; row++)
            {
                double mean = input.Skip(row * 3).Take(3).Average(v => (double)v);
                double variance = input.Skip(row * 3).Take(3).Sum(v => Math.Pow(v - mean, 2)) / 3;
                for (int c = 0; c < 3; c++) Near(variance + epsilon == 0 ? beta[c] : (input[row * 3 + c] - mean) / Math.Sqrt(variance + epsilon) * gamma[c] + beta[c], output[row * 3 + c]);
            }
        }
    }

    private static void Softmax(TestContext _)
    {
        float[] output = new float[2];
        TransformerKernels.SoftmaxRows([0, 0], output, 1, 2, default);
        Near(.5, output[0], 0); Near(.5, output[1], 0);
        float[] input = [1000, 1001, 999, -1000, -1001, -999, float.MaxValue, -float.MaxValue, 0];
        output = new float[9]; TransformerKernels.SoftmaxRows(input, output, 3, 3, default);
        for (int row = 0; row < 3; row++)
        {
            // Divide by exp(anchor) analytically to avoid the oracle's overflow too.
            double anchor = input.Skip(row * 3).Take(3).Max();
            double sum = input.Skip(row * 3).Take(3).Sum(v => Math.Exp(v - anchor));
            for (int c = 0; c < 3; c++) Near(Math.Exp(input[row * 3 + c] - anchor) / sum, output[row * 3 + c], 1e-7);
        }
    }

    // Independent composite Simpson integration of the Gaussian, no production coefficients.
    private static double TrueErf(double x)
    {
        int n = 2048; double end = Math.Abs(x), h = end / n, sum = 1 + Math.Exp(-end * end);
        for (int i = 1; i < n; i++) sum += (i % 2 == 0 ? 2 : 4) * Math.Exp(-Math.Pow(i * h, 2));
        return Math.CopySign(sum * h / 3 * 2 / Math.Sqrt(Math.PI), x);
    }

    private static void Gelu(TestContext _)
    {
        float[] input = Enumerable.Range(0, 481).Select(i => (i - 240) / 20f).ToArray(), output = new float[input.Length];
        TransformerKernels.GeluErf(input, output, default);
        double maxError = 0;
        for (int i = 0; i < input.Length; i++)
        {
            double expected = .5 * input[i] * (1 + TrueErf(input[i] / Math.Sqrt(2)));
            Near(expected, output[i], 9e-7); maxError = Math.Max(maxError, Math.Abs(expected - output[i]));
        }
        Near(0, output[240], 0);
        // Frozen Python math.erf values also distinguish exact-erf from tanh GELU.
        float[] frozen = new float[4]; TransformerKernels.GeluErf([-3, -1, 1, 3], frozen, default);
        double[] expectedFrozen = [-.00404969409489031, -.15865525393145707, .8413447460685429, 2.99595030590511];
        for (int i = 0; i < 4; i++) Near(expectedFrozen[i], frozen[i], 4e-7);
        Console.WriteLine($"METRIC GELU Gaussian-integration samples={input.Length}, maxabs={maxError:R}, cap=9e-7");
    }

    private static void Swish(TestContext _)
    {
        float[] input = [-1000, -100, -20, -3, -1, 0, 1, 3, 20, 100, 1000, float.MaxValue, -float.MaxValue], output = new float[input.Length];
        TransformerKernels.Swish(input, output, default);
        for (int i = 0; i < input.Length; i++) Near(input[i] / (1 + Math.Exp(-(double)input[i])), output[i], Math.Max(1e-7, Math.Abs(input[i]) * 1e-7));
    }

    private static void Attention(TestContext _)
    {
        const int heads = 2, nq = 3, nk = 5, width = 3;
        float[] q = Enumerable.Range(0, heads * nq * width).Select(i => (i - 7) / 8f).ToArray();
        float[] k = Enumerable.Range(0, heads * nk * width).Select(i => (i % 9 - 4) / 7f).ToArray();
        float[] v = Enumerable.Range(0, heads * nk * width).Select(i => (i - 10) / 3f).ToArray();
        foreach (bool causal in new[] { false, true }) foreach (int offset in new[] { -1, 1, int.MaxValue }) foreach (float scale in new[] { 0f, -.75f, .37f })
        {
            byte[] mask = [1, 0, 2, 1, 0]; float[] output = new float[q.Length];
            TransformerKernels.Attention(q, k, v, mask, output, new float[nk], heads, nq, nk, width, offset, causal, scale, default);
            for (int h = 0; h < heads; h++) for (int i = 0; i < nq; i++)
            {
                double[] weights = new double[nk];
                for (int j = 0; j < nk; j++)
                {
                    double dot = Enumerable.Range(0, width).Sum(d => (double)q[(h * nq + i) * width + d] * k[(h * nk + j) * width + d]);
                    weights[j] = mask[j] != 0 && (!causal || j <= (long)offset + i) ? Math.Exp(dot * scale) : 0;
                }
                double total = weights.Sum();
                for (int d = 0; d < width; d++) Near(total == 0 ? 0 : Enumerable.Range(0, nk).Sum(j => weights[j] * v[(h * nk + j) * width + d]) / total, output[(h * nq + i) * width + d]);
            }
        }
        float[] extreme = new float[1];
        TransformerKernels.Attention([float.MaxValue], [float.MaxValue, -float.MaxValue], [3, 7], [], extreme, new float[2], 1, 1, 2, 1, 0, false, float.MaxValue, default);
        Near(3, extreme[0], 0);
    }

    private static void Masked(TestContext _)
    {
        float[] output = [99, 99];
        TransformerKernels.Attention([1, 2], [3, 4], [5, 6], [0], output, new float[1], 1, 1, 1, 2, 0, false, 1, default);
        foreach (float value in output) Near(0, value, 0);
        TransformerKernels.Attention([1, 2], [], [], [], output, [], 1, 1, 0, 2, 0, false, 1, default);
        foreach (float value in output) Near(0, value, 0);
        TransformerKernels.Attention([1, 2], [3, 4], [5, 6], [], output, new float[1], 1, 1, 1, 2, 0, false, 1, default);
        Near(5, output[0], 0); Near(6, output[1], 0);
    }

    private static void Shapes(TestContext _)
    {
        TensorOps.AddBiasRows([], [], [], int.MaxValue, 0, default); TensorOps.AddResidual([], [], [], default);
        TransformerKernels.LayerNorm([], [], [], [], int.MaxValue, 0, 0, default);
        TransformerKernels.SoftmaxRows([], [], int.MaxValue, 0, default);
        TransformerKernels.GeluErf([], [], default); TransformerKernels.Swish([], [], default);
        TransformerKernels.Attention([], [], [], [], [], [], 0, 1, 0, 1, 0, false, 1, default);
        AssertEx.Throws<OverflowException>(() => TransformerKernels.LayerNorm([], [], [], [], int.MaxValue, 2, 0, default));
        AssertEx.Throws<OverflowException>(() => TransformerKernels.SoftmaxRows([], [], int.MaxValue, 2, default));
        AssertEx.Throws<OverflowException>(() => TensorOps.AddBiasRows([], [], [], int.MaxValue, 2, default));
        AssertEx.Throws<OverflowException>(() => TransformerKernels.Attention([], [], [], [], [], [], int.MaxValue, 2, 1, 1, 0, false, 1, default));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => TransformerKernels.SoftmaxRows([], [], -1, 0, default));
    }

    private static void InvalidShapes(TestContext _)
    {
        float[] output = [91, 91];
        AssertEx.Throws<ArgumentException>(() => TensorOps.AddBiasRows([1, 2], [1], output, 1, 2, default));
        AssertEx.Throws<ArgumentException>(() => TensorOps.AddResidual([1], [1, 2], output, default));
        AssertEx.Throws<ArgumentException>(() => TransformerKernels.LayerNorm([1, 2], [1], [0, 0], output, 1, 2, 0, default));
        AssertEx.Throws<ArgumentException>(() => TransformerKernels.SoftmaxRows([1], output, 1, 2, default));
        AssertEx.Throws<ArgumentException>(() => TransformerKernels.GeluErf([1], output, default));
        AssertEx.Throws<ArgumentException>(() => TransformerKernels.Swish([1], output, default));
        AssertEx.Throws<ArgumentException>(() => TransformerKernels.Attention([1, 2], [1, 2], [1, 2], [1, 1], output, [0], 1, 1, 1, 2, 0, false, 1, default));
        AssertEx.Throws<ArgumentException>(() => TransformerKernels.Attention([1, 2], [1, 2], [1, 2], [], output, [], 1, 1, 1, 2, 0, false, 1, default));
        foreach (float value in output) Near(91, value, 0);
    }

    private static void Aliases(TestContext _)
    {
        float[] data = [1, 2, 3, 4, 5, 6];
        foreach (int start in new[] { 0, 1 })
        {
            AssertEx.Throws<ArgumentException>(() => TensorOps.AddResidual(data.AsSpan(0, 2), [1, 2], data.AsSpan(start, 2), default));
            AssertEx.Throws<ArgumentException>(() => TensorOps.AddResidual([1, 2], data.AsSpan(0, 2), data.AsSpan(start, 2), default));
            AssertEx.Throws<ArgumentException>(() => TensorOps.AddBiasRows([1, 2], data.AsSpan(0, 2), data.AsSpan(start, 2), 1, 2, default));
            AssertEx.Throws<ArgumentException>(() => TensorOps.AddBiasRows(data.AsSpan(0, 2), [1, 2], data.AsSpan(start, 2), 1, 2, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.LayerNorm(data.AsSpan(0, 2), [1, 1], [0, 0], data.AsSpan(start, 2), 1, 2, 0, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.LayerNorm([1, 2], data.AsSpan(0, 2), [0, 0], data.AsSpan(start, 2), 1, 2, 0, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.LayerNorm([1, 2], [1, 1], data.AsSpan(0, 2), data.AsSpan(start, 2), 1, 2, 0, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.SoftmaxRows(data.AsSpan(0, 2), data.AsSpan(start, 2), 1, 2, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.GeluErf(data.AsSpan(0, 2), data.AsSpan(start, 2), default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.Swish(data.AsSpan(0, 2), data.AsSpan(start, 2), default));
        }
        for (int operand = 0; operand < 3; operand++)
        {
            int p = operand;
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.Attention(p == 0 ? data.AsSpan(0, 2) : new float[2], p == 1 ? data.AsSpan(0, 2) : new float[2], p == 2 ? data.AsSpan(0, 2) : new float[2], [], data.AsSpan(1, 2), new float[1], 1, 1, 1, 2, 0, false, 1, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.Attention(p == 0 ? data.AsSpan(0, 2) : new float[2], p == 1 ? data.AsSpan(0, 2) : new float[2], p == 2 ? data.AsSpan(0, 2) : new float[2], [], new float[2], data.AsSpan(1, 1), 1, 1, 1, 2, 0, false, 1, default));
        }
        AssertEx.Throws<ArgumentException>(() => TransformerKernels.Attention([1, 2], [1, 2], [1, 2], [], data.AsSpan(0, 2), data.AsSpan(1, 1), 1, 1, 1, 2, 0, false, 1, default));
        AssertEx.Throws<ArgumentException>(() => TransformerKernels.Attention([1, 2], [1, 2], [1, 2], MemoryMarshal.AsBytes(data.AsSpan(0, 1)).Slice(0, 1), data.AsSpan(0, 2), new float[1], 1, 1, 1, 2, 0, false, 1, default));
        AssertEx.Throws<ArgumentException>(() => TransformerKernels.Attention([1, 2], [1, 2], [1, 2], MemoryMarshal.AsBytes(data.AsSpan(0, 1)).Slice(0, 1), new float[2], data.AsSpan(0, 1), 1, 1, 1, 2, 0, false, 1, default));
        AssertEx.True(data.SequenceEqual(new float[] { 1, 2, 3, 4, 5, 6 }));
    }

    private static void MaskAliasChunks(TestContext _)
    {
        // Exercise the actual private helper's 65,536-float boundary with ordinary valid
        // spans. No multi-GiB allocation or artificial span length is needed.
        const int chunkFloats = 65_536, width = chunkFloats + 2;
        float[] writable = Enumerable.Repeat(91f, width).ToArray();
        float[] q = new float[width], kv = new float[2 * width];
        foreach (int byteOffset in new[] { chunkFloats * 4 - 1, chunkFloats * 4, chunkFloats * 4 + 1, width * 4 - 2 })
        {
            // Two-byte masks straddle the boundary, start on it, and exercise the last tail.
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.Attention(q, kv, kv,
                MemoryMarshal.AsBytes(writable.AsSpan()).Slice(byteOffset, 2), writable, new float[2],
                1, 1, 2, width, 0, false, 1, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.Attention([1], [1, 1], [2, 4],
                MemoryMarshal.AsBytes(writable.AsSpan()).Slice(byteOffset, 2), new float[1], writable,
                1, 1, 2, 1, 0, false, 1, default));
        }
        AssertEx.True(writable.All(v => v == 91), "Alias rejection must precede all writes.");
        // Empty active tensors still validate the entire scratch capacity for mask aliases.
        AssertEx.Throws<ArgumentException>(() => TransformerKernels.Attention([], [], [],
            MemoryMarshal.AsBytes(writable.AsSpan(chunkFloats, 1)).Slice(0, 2), [], writable,
            0, 1, 2, 1, 0, false, 1, default));
        TransformerKernels.Attention([], [], [], [1, 1], [], writable, 0, 1, 2, 1, 0, false, 1, default);
        TransformerKernels.Attention([], [], [], [], [], writable, 0, 1, 2, 1, 0, false, 1, default);
        AssertEx.True(writable.All(v => v == 91), "Empty attention must not touch scratch.");
        float[] result = new float[1];
        TransformerKernels.Attention([1], [1, 1], [2, 4], [1, 1], result, writable, 1, 1, 2, 1, 0, false, 1, default);
        Near(3, result[0], 0); AssertEx.True(writable.Skip(2).All(v => v == 91));
    }

    private static void Nonfinite(TestContext _)
    {
        foreach (float bad in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            float[] output = [99];
            AssertEx.Throws<ArgumentException>(() => TensorOps.AddBiasRows([1], [bad], output, 1, 1, default));
            AssertEx.Throws<ArgumentException>(() => TensorOps.AddResidual([1], [bad], output, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.LayerNorm([bad], [1], [0], output, 1, 1, 0, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.LayerNorm([1], [bad], [0], output, 1, 1, 0, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.LayerNorm([1], [1], [bad], output, 1, 1, 0, default));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => TransformerKernels.LayerNorm([1], [1], [0], output, 1, 1, bad, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.SoftmaxRows([bad], output, 1, 1, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.GeluErf([bad], output, default));
            AssertEx.Throws<ArgumentException>(() => TransformerKernels.Swish([bad], output, default));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => TransformerKernels.Attention([1], [1], [1], [], output, [0], 1, 1, 1, 1, 0, false, bad, default));
            for (int p = 0; p < 3; p++) AssertEx.Throws<ArgumentException>(() => TransformerKernels.Attention([p == 0 ? bad : 1], [p == 1 ? bad : 1], [p == 2 ? bad : 1], [0], output, [0], 1, 1, 1, 1, 0, false, 1, default));
            Near(99, output[0], 0);
        }
        AssertEx.Throws<ArgumentOutOfRangeException>(() => TransformerKernels.LayerNorm([1], [1], [0], new float[1], 1, 1, -1, default));
    }

    private static void Guards(TestContext _)
    {
        byte[] bytes = Enumerable.Repeat((byte)0xA7, 36).ToArray(), scratch = Enumerable.Repeat((byte)0xD3, 20).ToArray();
        for (int op = 0; op < 7; op++)
        {
            Span<float> output = MemoryMarshal.Cast<byte, float>(bytes.AsSpan(4, 28));
            switch (op)
            {
                case 0: TensorOps.AddBiasRows([1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7], output, 1, 7, default); break;
                case 1: TensorOps.AddResidual([1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7], output, default); break;
                case 2: TransformerKernels.LayerNorm([1, 2, 3, 4, 5, 6, 7], [1, 1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0, 0], output, 1, 7, 1e-5f, default); break;
                case 3: TransformerKernels.SoftmaxRows([1, 2, 3, 4, 5, 6, 7], output, 1, 7, default); break;
                case 4: TransformerKernels.GeluErf([1, 2, 3, 4, 5, 6, 7], output, default); break;
                case 5: TransformerKernels.Swish([1, 2, 3, 4, 5, 6, 7], output, default); break;
                case 6: TransformerKernels.Attention([1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7], [], output, MemoryMarshal.Cast<byte, float>(scratch.AsSpan(4, 12)), 1, 1, 1, 7, 0, false, 1, default); break;
            }
            AssertEx.True(bytes.Take(4).Concat(bytes.Skip(32)).All(b => b == 0xA7));
            AssertEx.True(scratch.Take(4).Concat(scratch.Skip(8)).All(b => b == 0xD3));
        }
    }

    private static void Cancellation(TestContext _)
    {
        float[] output = [97, 97], scratch = [98]; CancellationToken token = new(true);
        AssertEx.Throws<OperationCanceledException>(() => TensorOps.AddBiasRows([1, 2], [1, 2], output, 1, 2, token));
        AssertEx.Throws<OperationCanceledException>(() => TensorOps.AddResidual([1, 2], [1, 2], output, token));
        AssertEx.Throws<OperationCanceledException>(() => TransformerKernels.LayerNorm([1, 2], [1, 1], [0, 0], output, 1, 2, 0, token));
        AssertEx.Throws<OperationCanceledException>(() => TransformerKernels.SoftmaxRows([1, 2], output, 1, 2, token));
        AssertEx.Throws<OperationCanceledException>(() => TransformerKernels.GeluErf([1, 2], output, token));
        AssertEx.Throws<OperationCanceledException>(() => TransformerKernels.Swish([1, 2], output, token));
        AssertEx.Throws<OperationCanceledException>(() => TransformerKernels.Attention([1, 2], [1, 2], [1, 2], [], output, scratch, 1, 1, 1, 2, 0, false, 1, token));
        AssertEx.True(output.All(v => v == 97) && scratch[0] == 98);
        AssertEx.Throws<OperationCanceledException>(() => TransformerKernels.SoftmaxRows([], [], 0, 0, token));
    }

    private static void LiveCancellation(TestContext _)
    {
        const int width = 128, count = 4096;
        float[] input = Enumerable.Repeat(.1f, count * width).ToArray(), output = Enumerable.Repeat(97f, input.Length).ToArray(), scratch = new float[count];
        using CancellationTokenSource cancel = new(); using ManualResetEventSlim entered = new();
        Task worker = Task.Run(() => { entered.Set(); AssertEx.Throws<OperationCanceledException>(() => TransformerKernels.Attention(input, input, input, [], output, scratch, 1, count, count, width, 0, false, 1, cancel.Token)); });
        AssertEx.True(entered.Wait(TimeSpan.FromSeconds(5)));
        // Observe a published prefix before cancellation, so this cannot pass via pre-cancel.
        bool progressed = SpinWait.SpinUntil(() => Volatile.Read(ref output[0]) != 97, TimeSpan.FromSeconds(5));
        cancel.Cancel(); AssertEx.True(progressed, "Attention must have entered its math before live cancellation.");
        AssertEx.True(worker.Wait(TimeSpan.FromSeconds(5)), "Attention must observe live cancellation within bounded element chunks.");
        Near(97, output[^1], 0);
    }

    private static void Allocation(TestContext _)
    {
        float[] input = Enumerable.Repeat(.1f, 35).ToArray(), gamma = Enumerable.Repeat(1f, 7).ToArray(), beta = new float[7], output = new float[35], scratch = new float[5];
        for (int n = 0; n < 2; n++)
        {
            long start = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 100; i++)
            {
                TensorOps.AddBiasRows(input, beta, output, 5, 7, default); TensorOps.AddResidual(input, input, output, default);
                TransformerKernels.LayerNorm(input, gamma, beta, output, 5, 7, 1e-5f, default); TransformerKernels.SoftmaxRows(input, output, 5, 7, default);
                TransformerKernels.GeluErf(input, output, default); TransformerKernels.Swish(input, output, default);
                TransformerKernels.Attention(input, input, input, [], output, scratch, 1, 5, 5, 7, 0, false, .5f, default);
            }
            long bytes = GC.GetAllocatedBytesForCurrentThread() - start;
            if (n == 1) { Console.WriteLine($"METRIC warm seven-kernel calls=700, managed allocation={bytes} bytes"); AssertEx.Equal(0L, bytes); }
        }
    }
}
