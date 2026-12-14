using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime.Kernels.Scalar;
namespace Maomi.LLM.Runtime.Tests.Kernels;

internal static class ScalarBoundaryTests
{
    internal static IReadOnlyList<TestCase> All { get; } = [new("official-oracle-digests-and-exact-block-values", Blocks), new("half-bit-patterns-and-special-values", Half), new("float-tiled-gemm-large-tails-and-zero-inner", Tails), new("encoded-f32-f16-gemm-and-byte-strides", Encoded), new("cancellation-alias-and-scratch-contract", Guards), new("empty-row-views-positive-and-overflowing-strides", EmptyRows), new("zero-inner-gemv-gemm-positive-strides", ZeroInner)];
    private static void EmptyRows(TestContext _)
    {
        foreach (int stride in new[] { 32, int.MaxValue })
        {
            ReadOnlyMatrixView readOnly = new([], 3, 0, stride);
            MatrixView writable = new([], 3, 0, stride);
            for (int row = 0; row < 3; row++)
            {
                AssertEx.Equal(0, readOnly.Row(row).Length);
                AssertEx.Equal(0, writable.Row(row).Length);
            }
            AssertEx.Throws<ArgumentOutOfRangeException>(() => new ReadOnlyMatrixView([], 3, 0, stride).Row(-1));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => new ReadOnlyMatrixView([], 3, 0, stride).Row(3));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => new MatrixView([], 3, 0, stride).Row(-1));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => new MatrixView([], 3, 0, stride).Row(3));
        }
        foreach ((WeightEncoding encoding, int blockBytes) in new[] { (WeightEncoding.F32, 4), (WeightEncoding.F16, 2), (WeightEncoding.Q8_0, 34), (WeightEncoding.Q4_0, 18) })
        foreach (int stride in new[] { blockBytes, int.MaxValue / blockBytes * blockBytes })
        {
            EncodedMatrixView encoded = new([], encoding, 3, 0, stride);
            for (int row = 0; row < 3; row++) AssertEx.Equal(0, encoded.Row(row).Length);
            AssertEx.Throws<ArgumentOutOfRangeException>(() => new EncodedMatrixView([], encoding, 3, 0, stride).Row(-1));
            AssertEx.Throws<ArgumentOutOfRangeException>(() => new EncodedMatrixView([], encoding, 3, 0, stride).Row(3));
        }
        AssertEx.Throws<ArgumentOutOfRangeException>(() => new ReadOnlyMatrixView([], 0, 0, 32).Row(0));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => new MatrixView([], 0, 0, 32).Row(0));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => new EncodedMatrixView([], WeightEncoding.F32, 0, 0, 32).Row(0));
    }
    private static void ZeroInner(TestContext _)
    {
        foreach (int stride in new[] { 32, int.MaxValue })
        {
            float[] result = [99, 99, 99];
            FloatKernels.Gemv(new([], 3, 0, stride), [], result);
            AssertEx.True(result.All(value => value == 0));
            float[] matrix = Enumerable.Repeat(99f, 6).ToArray();
            FloatKernels.Gemm(new([], 3, 0, stride), new([], 2, 0, stride), new(matrix, 2, 3, 3));
            AssertEx.True(matrix.All(value => value == 0));
        }
        foreach ((WeightEncoding encoding, int blockBytes) in new[] { (WeightEncoding.F32, 4), (WeightEncoding.F16, 2), (WeightEncoding.Q8_0, 34), (WeightEncoding.Q4_0, 18) })
        {
            int stride = int.MaxValue / blockBytes * blockBytes;
            float[] result = [99, 99, 99];
            QuantizedKernels.Gemv(new([], encoding, 3, 0, stride), [], result);
            AssertEx.True(result.All(value => value == 0));
            float[] matrix = Enumerable.Repeat(99f, 6).ToArray();
            QuantizedKernels.Gemm(new([], encoding, 3, 0, stride), new([], 2, 0, int.MaxValue), new(matrix, 2, 3, 3));
            AssertEx.True(matrix.All(value => value == 0));
        }
    }
    private static void Blocks(TestContext context)
    {
        using JsonDocument manifest = JsonDocument.Parse(File.ReadAllBytes(context.GetFixturePath("scalar/manifest.json")));
        AssertEx.Equal("0.19.0", manifest.RootElement.GetProperty("version").GetString()); AssertEx.Equal(2, manifest.RootElement.GetProperty("quantizationVersion").GetInt32());
        foreach (JsonElement file in manifest.RootElement.GetProperty("files").EnumerateArray()) { byte[] bytes = File.ReadAllBytes(context.GetFixturePath("scalar/" + file.GetProperty("name").GetString())); AssertEx.Equal(file.GetProperty("bytes").GetInt32(), bytes.Length); AssertEx.Equal(file.GetProperty("sha256").GetString(), Convert.ToHexStringLower(SHA256.HashData(bytes))); }
        foreach ((string name, WeightEncoding type, int blockBytes) in new[] { ("q8_0", WeightEncoding.Q8_0, 34), ("q4_0", WeightEncoding.Q4_0, 18) })
        {
            byte[] bytes = File.ReadAllBytes(context.GetFixturePath($"scalar/{name}.bin")); byte[] expected = File.ReadAllBytes(context.GetFixturePath($"scalar/{name}.f32le")); float[] result = new float[32];
            for (int row = 0; row < 4; row++) { QuantizedKernels.DecodeBlock(bytes.AsSpan(row * blockBytes, blockBytes), type, result); for (int i = 0; i < 32; i++) { float value = BinaryPrimitives.ReadSingleLittleEndian(expected.AsSpan((row * 32 + i) * 4)); AssertEx.Equal(BitConverter.SingleToInt32Bits(value), BitConverter.SingleToInt32Bits(result[i])); } }
        }
    }
    private static void Half(TestContext _)
    {
        foreach (ushort bits in new ushort[] { 0, 0x8000, 1, 0x3ff, 0x400, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e00 })
        {
            byte[] bytes = new byte[2]; BinaryPrimitives.WriteUInt16LittleEndian(bytes, bits); float[] actual = new float[1]; QuantizedKernels.Gemv(new(bytes, WeightEncoding.F16, 1, 1, 2), [1], actual);
            float expected = bits switch { 0 or 0x8000 => 0, 1 => MathF.Pow(2, -24), 0x3ff => 1023 * MathF.Pow(2, -24), 0x400 => MathF.Pow(2, -14), 0x3c00 => 1, 0xbc00 => -1, 0x7bff => 65504, 0xfbff => -65504, 0x7c00 => float.PositiveInfinity, 0xfc00 => float.NegativeInfinity, _ => float.NaN };
            AssertEx.True(float.IsNaN(expected) ? float.IsNaN(actual[0]) : expected == actual[0]);
        }
    }
    private static void Tails(TestContext _)
    {
        const int outs = 7, inner = 67, batch = 5; float[] w = new float[outs * 70], a = new float[batch * 69], c = Enumerable.Repeat(111f, batch * 10).ToArray();
        for (int r = 0; r < outs; r++) for (int k = 0; k < inner; k++) w[r * 70 + k] = (r - k) * 0.03125f;
        for (int r = 0; r < batch; r++) for (int k = 0; k < inner; k++) a[r * 69 + k] = (r + k) * 0.0625f;
        ReadOnlyMatrixView weights = new(w, outs, inner, 70), activation = new(a, batch, inner, 69); MatrixView destination = new(c, batch, outs, 10);
        FloatKernels.Gemm(weights, activation, destination);
        for (int b = 0; b < batch; b++) { for (int o = 0; o < outs; o++) { double sum = 0; for (int k = 0; k < inner; k++) sum += (double)w[o * 70 + k] * a[b * 69 + k]; AssertEx.Equal((float)sum, c[b * 10 + o]); } for (int o = outs; o < 10; o++) AssertEx.Equal(111f, c[b * 10 + o]); }
        long start = GC.GetAllocatedBytesForCurrentThread(); for (int n = 0; n < 100; n++) FloatKernels.Gemm(weights, activation, destination); AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - start);
        FloatKernels.Gemm(new([], 0, 0, 0), new([], int.MaxValue, 0, 0), new([], int.MaxValue, 0, 0));
        QuantizedKernels.Gemm(new([], WeightEncoding.F16, 0, 0, 0), new([], int.MaxValue, 0, 0), new([], int.MaxValue, 0, 0));
        float[] zeros = Enumerable.Repeat(9f, 6).ToArray(); FloatKernels.Gemm(new([], 2, 0, 0), new([], 3, 0, 0), new(zeros, 3, 2, 2)); AssertEx.True(zeros.All(x => x == 0));
    }
    private static void Encoded(TestContext context)
    {
        foreach (WeightEncoding type in new[] { WeightEncoding.F32, WeightEncoding.F16 })
        {
            int unit = type == WeightEncoding.F32 ? 4 : 2; byte[] weights = new byte[5 * 39 * unit]; float[] a = new float[3 * 38]; float[] c = Enumerable.Repeat(999f, 3 * 7).ToArray();
            for (int r = 0; r < 5; r++) for (int k = 0; k < 35; k++) { float value = (r - k) * 0.125f; if (unit == 4) BinaryPrimitives.WriteSingleLittleEndian(weights.AsSpan((r * 39 + k) * unit), value); else BinaryPrimitives.WriteUInt16LittleEndian(weights.AsSpan((r * 39 + k) * unit), BitConverter.HalfToUInt16Bits((System.Half)value)); }
            for (int b = 0; b < 3; b++) for (int k = 0; k < 35; k++) a[b * 38 + k] = (b + k) * 0.25f;
            QuantizedKernels.Gemm(new(weights, type, 5, 35, 39 * unit), new(a, 3, 35, 38), new(c, 3, 5, 7));
            for (int b = 0; b < 3; b++) for (int o = 0; o < 5; o++) { double sum = 0; for (int k = 0; k < 35; k++) sum += (o - k) * 0.125 * (b + k) * 0.25; AssertEx.Equal((float)sum, c[b * 7 + o]); }
            AssertEx.Equal(999f, c[5]);
        }
        foreach ((string name, WeightEncoding type, int blockBytes) in new[] { ("q8_0", WeightEncoding.Q8_0, 34), ("q4_0", WeightEncoding.Q4_0, 18) })
        {
            byte[] raw = File.ReadAllBytes(context.GetFixturePath($"scalar/{name}.bin")); byte[] padded = new byte[6 * blockBytes]; raw.AsSpan(0, blockBytes * 2).CopyTo(padded); raw.AsSpan(blockBytes * 2, blockBytes * 2).CopyTo(padded.AsSpan(blockBytes * 3));
            float[] input = Enumerable.Repeat(1f, 64).ToArray(), result = new float[2], other = new float[4]; QuantizedKernels.Gemv(new(padded, type, 2, 64, blockBytes * 3), input, result); QuantizedKernels.Gemv(new(raw, type, 4, 32, blockBytes), input.AsSpan(0, 32), other); AssertEx.Equal(other[0] + other[1], result[0]); AssertEx.Equal(other[2] + other[3], result[1]);
        }
    }
    private static void Guards(TestContext _)
    {
        float[] data = [1, 2, 3, 4]; byte[] encoded = new byte[128];
        AssertEx.Throws<ArgumentException>(() => FloatKernels.Gemm(new(data, 2, 2, 2), new(data, 2, 2, 2), new(data, 2, 2, 2)));
        AssertEx.Throws<ArgumentException>(() => QuantizedKernels.Gemv(new(MemoryMarshal.AsBytes(data.AsSpan()), WeightEncoding.F32, 2, 2, 8), [1, 1], data.AsSpan(0, 2)));
        AssertEx.Throws<ArgumentException>(() => QuantizedKernels.DecodeBlock(encoded.AsSpan(0, 18), WeightEncoding.Q4_0, MemoryMarshal.Cast<byte, float>(encoded.AsSpan())));
        AssertEx.Throws<ArgumentException>(() => new EncodedMatrixView(new byte[70], WeightEncoding.Q8_0, 2, 32, 35));
        AssertEx.Throws<ArgumentException>(() => QuantizedKernels.DecodeBlock(new byte[17], WeightEncoding.Q4_0, new float[32]));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => new EncodedMatrixView([], (WeightEncoding)99, 0, 0, 0));
        CancellationToken canceled = new(true); AssertEx.Throws<OperationCanceledException>(() => FloatKernels.Gemv(new(data, 2, 2, 2), [1, 1], new float[2], canceled));
        AssertEx.Throws<OperationCanceledException>(() => FloatKernels.Gemm(new(data, 2, 2, 2), new(data, 2, 2, 2), new(new float[4], 2, 2, 2), canceled));
        AssertEx.Throws<OperationCanceledException>(() => QuantizedKernels.Gemv(new(new byte[34], WeightEncoding.Q8_0, 1, 32, 34), new float[32], new float[1], canceled));
        AssertEx.Throws<OperationCanceledException>(() => QuantizedKernels.Gemm(new(new byte[34], WeightEncoding.Q8_0, 1, 32, 34), new(new float[32], 1, 32, 32), new(new float[1], 1, 1, 1), canceled));
    }
}



