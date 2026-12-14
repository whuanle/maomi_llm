using Maomi.LLM.Runtime.Kernels.Scalar;
namespace Maomi.LLM.Runtime.Tests.Kernels;

internal static class ScalarKernelTests
{
    internal static IReadOnlyList<TestCase> All { get; } = [new("float-gemv-and-tiled-gemm", Float), new("quantized-fixed-official-oracles", Quant), new("shape-stride-alias-guards", Guards)];
    private static void Float(TestContext _)
    {
        float[] w = [1, 2, 3, 99, -1, 4, 2, 99]; float[] x = [2, 3, 4]; float[] y = new float[2];
        FloatKernels.Gemv(new(w, 2, 3, 4), x, y); AssertEx.Equal(20f, y[0]); AssertEx.Equal(18f, y[1]);
        float[] a = [2, 3, 4, 99, 1, 0, -1, 99, 0.5f, 2, -3, 99]; float[] c = Enumerable.Repeat(77f, 12).ToArray();
        FloatKernels.Gemm(new(w, 2, 3, 4), new(a, 3, 3, 4), new(c, 3, 2, 4));
        for (int b = 0; b < 3; b++) for (int o = 0; o < 2; o++) { double sum = 0; for (int k = 0; k < 3; k++) sum += (double)w[o * 4 + k] * a[b * 4 + k]; AssertEx.Equal((float)sum, c[b * 4 + o]); }
        AssertEx.Equal(77f, c[2]);
        byte[] half = Convert.FromHexString("003C00C000380000");
        QuantizedKernels.Gemv(new(half, WeightEncoding.F16, 1, 3, 8), x, y.AsSpan(0, 1)); AssertEx.Equal(-2f, y[0]);
    }
    private static void Quant(TestContext context)
    {
        foreach ((string name, WeightEncoding type) in new[] { ("q8_0", WeightEncoding.Q8_0), ("q4_0", WeightEncoding.Q4_0) })
        {
            byte[] bytes = File.ReadAllBytes(context.GetFixturePath($"scalar/{name}.bin"));
            byte[] expected = File.ReadAllBytes(context.GetFixturePath($"scalar/{name}.f32le"));
            float[] ones = Enumerable.Repeat(1f, 32).ToArray(); float[] output = new float[4];
            EncodedMatrixView weights = new(bytes, type, 4, 32, bytes.Length / 4);
            float[] activations = new float[5 * 35]; for (int b = 0; b < 5; b++) for (int k = 0; k < 32; k++) activations[b * 35 + k] = (k - 9) * 0.125f + b;
            float[] result = new float[5 * 7]; QuantizedKernels.Gemm(weights, new(activations, 5, 32, 35), new(result, 5, 4, 7));
            for (int b = 0; b < 5; b++) for (int o = 0; o < 4; o++) { double sum = 0; for (int k = 0; k < 32; k++) sum += (double)System.Buffers.Binary.BinaryPrimitives.ReadSingleLittleEndian(expected.AsSpan((o * 32 + k) * 4)) * activations[b * 35 + k]; AssertEx.True(Math.Abs((float)sum - result[b * 7 + o]) <= Math.Max(0.0001, Math.Abs(sum) * 1e-5)); }
            QuantizedKernels.Gemv(weights, ones, output);
            for (int o = 0; o < 4; o++) { float sum = 0; for (int k = 0; k < 32; k++) sum += System.Buffers.Binary.BinaryPrimitives.ReadSingleLittleEndian(expected.AsSpan((o * 32 + k) * 4)); AssertEx.Equal(sum, output[o]); }
            long before = GC.GetAllocatedBytesForCurrentThread(); for (int n = 0; n < 100; n++) { QuantizedKernels.Gemv(weights, ones, output); QuantizedKernels.Gemm(weights, new(activations, 5, 32, 35), new(result, 5, 4, 7)); }
            AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
        }
    }
    private static void Guards(TestContext _)
    {
        AssertEx.Throws<ArgumentException>(() => new EncodedMatrixView(new byte[34], WeightEncoding.Q8_0, 1, 31, 34));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => new MatrixView(new float[3], 2, 2, 2));
        AssertEx.Throws<OverflowException>(() => new MatrixView([], int.MaxValue, 1, int.MaxValue));
        float[] overlap = [1, 2, 3, 4]; AssertEx.Throws<ArgumentException>(() => FloatKernels.Gemv(new(overlap, 2, 2, 2), overlap.AsSpan(0, 2), overlap.AsSpan(2, 2)));
        FloatKernels.Gemm(new([], 0, 0, 0), new([], 0, 0, 0), new([], 0, 0, 0));
    }
}
