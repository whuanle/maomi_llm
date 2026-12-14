using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Tests.Execution;

internal static partial class DispatchTests
{
    internal static IReadOnlyList<TestCase> Core { get; } = [new("prepared-isa-fallback-and-force-errors", Selection), new("signed-dot-extremes-unaligned-tails-wrap", Integer), new("float-stride-tails-alias-cancel-oracle", Float), new("encoded-f32-f16-tails-and-byte-alias", Encoded), new("encoded-official-quant-golden", Quant), new("encoded-multi-block-ne0-and-padded-stride", MultiBlock), new("packed-random-unaligned-strides-zero-allocation-and-cancel", PackedRandom), new("avx2-half-all-bitpatterns-and-quant-special-scales", VectorDecode)];
    private static void Selection(TestContext _)
    {
        AssertEx.Equal(CpuKernelMode.Scalar, CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Auto }, false, false).Mode);
        AssertEx.Equal(EngineError.UnsupportedInstructionSet, AssertEx.Throws<EngineException>(() => CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Avx2 }, false, true)).Code);
        AssertEx.Equal(EngineError.UnsupportedInstructionSet, AssertEx.Throws<EngineException>(() => CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Avx2, Fma = FmaMode.Required }, true, false)).Code);
        AssertEx.True(!CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }).UsesFma);
        AssertEx.True(!CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }).UsesFma);
        if (!Avx2.IsSupported) AssertEx.Equal(EngineError.UnsupportedInstructionSet, AssertEx.Throws<EngineException>(() => CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Avx2 })).Code);
        AssertEx.Throws<ArgumentOutOfRangeException>(() => CpuKernelDispatch.Prepare(new() { Mode = (CpuKernelMode)99 }));
    }
    private static void Integer(TestContext _)
    {
        Random random = new(112358); sbyte[] a = new sbyte[300002], b = new sbyte[a.Length];
        for (int i = 0; i < a.Length; i++) { a[i] = (sbyte)random.Next(-128, 128); b[i] = (sbyte)random.Next(-128, 128); }
        foreach (CpuKernelDispatch dispatch in Modes())
        {
            random = new(112358); for (int i = 0; i < a.Length; i++) { a[i] = (sbyte)random.Next(-128, 128); b[i] = (sbyte)random.Next(-128, 128); }
            foreach (int length in new[] { 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 511, 300000 })
            {
                long wide = int.MaxValue; for (int i = 1; i <= length; i++) wide += (long)a[i] * b[i];
                AssertEx.Equal(unchecked((int)wide), unchecked(int.MaxValue + dispatch.DotI8(a.AsSpan(1, length), b.AsSpan(1, length))));
            }
            Array.Fill(a, (sbyte)-128); Array.Fill(b, (sbyte)-128);
            AssertEx.Equal(unchecked(300000 * 16384), dispatch.DotI8(a.AsSpan(1, 300000), b.AsSpan(1, 300000)));
            AssertEx.Throws<ArgumentException>(() => dispatch.DotI8(a, b.AsSpan(1)));
        }
    }
    private static void Float(TestContext _)
    {
        Random random = new(42);
        foreach (CpuKernelDispatch dispatch in Modes()) foreach (int k in new[] { 0, 1, 7, 8, 9, 31, 32, 33, 65 })
        {
            float[] w = new float[5 * (k + 3) + 1], x = new float[7 * (k + 2) + 1], y = Enumerable.Repeat(77f, 7 * 9).ToArray();
            for (int i = 0; i < w.Length; i++) w[i] = (float)(random.NextDouble() * 2 - 1);
            for (int i = 0; i < x.Length; i++) x[i] = (float)(random.NextDouble() * 2 - 1);
            dispatch.Gemm(new ReadOnlyMatrixView(w.AsSpan(1), 5, k, k + 3), new(x.AsSpan(1), 7, k, k + 2), new(y, 7, 5, 9));
            for (int r = 0; r < 7; r++) for (int o = 0; o < 5; o++) { double sum = 0; for (int j = 0; j < k; j++) sum += (double)w[1 + o * (k + 3) + j] * x[1 + r * (k + 2) + j]; Near(sum, y[r * 9 + o]); }
            AssertEx.Equal(77f, y[5]); float[] v = new float[5]; dispatch.Gemv(new ReadOnlyMatrixView(w.AsSpan(1), 5, k, k + 3), x.AsSpan(1, k), v);
            for (int o = 0; o < 5; o++) Near(y[o], v[o]);
            AssertEx.Throws<ArgumentException>(() => dispatch.Gemv(new ReadOnlyMatrixView(w, 5, k, k + 3), x.AsSpan(0, k), w.AsSpan(0, 5)));
            using CancellationTokenSource source = new(); source.Cancel();
            AssertEx.Throws<OperationCanceledException>(() => dispatch.Gemv(new ReadOnlyMatrixView(w, 5, k, k + 3), x.AsSpan(0, k), v, source.Token));
        }
    }
    private static void Encoded(TestContext _)
    {
        foreach (CpuKernelDispatch dispatch in Modes()) foreach (WeightEncoding encoding in new[] { WeightEncoding.F32, WeightEncoding.F16 }) foreach (int width in new[] { 0, 1, 7, 8, 9, 31, 32, 33, 65 })
        {
            int size = encoding == WeightEncoding.F32 ? 4 : 2, stride = (width + 3) * size; byte[] bytes = new byte[3 * stride]; float[] activation = new float[5 * (width + 2)], result = new float[5 * 6];
            for (int row = 0; row < 3; row++) for (int k = 0; k < width; k++)
            {
                float value = (row - 1) * 0.25f + (k % 7 - 3) * 0.125f;
                if (size == 4) System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(row * stride + k * size), value);
                else System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(row * stride + k * size), BitConverter.HalfToUInt16Bits((Half)value));
            }
            for (int i = 0; i < activation.Length; i++) activation[i] = (i % 9 - 4) * 0.25f;
            dispatch.Gemm(new EncodedMatrixView(bytes, encoding, 3, width, stride), new(activation, 5, width, width + 2), new(result, 5, 3, 6));
            for (int row = 0; row < 5; row++) for (int o = 0; o < 3; o++) { double expected = 0; for (int k = 0; k < width; k++) expected += ((o - 1) * 0.25 + (k % 7 - 3) * 0.125) * activation[row * (width + 2) + k]; Near(expected, result[row * 6 + o]); }
            float[] vector = new float[3]; dispatch.Gemv(new EncodedMatrixView(bytes, encoding, 3, width, stride), activation.AsSpan(0, width), vector); for (int o = 0; o < 3; o++) Near(result[o], vector[o]);
            Near(vector[0], dispatch.Dot(bytes.AsSpan(0, width * size), encoding, activation.AsSpan(0, width)));
        }
        foreach (CpuKernelDispatch dispatch in Modes())
        {
            float[] alias = new float[16];
            AssertEx.Throws<ArgumentException>(() => dispatch.Gemv(new EncodedMatrixView(System.Runtime.InteropServices.MemoryMarshal.AsBytes(alias.AsSpan()), WeightEncoding.F32, 1, 8, 32), new float[8], alias.AsSpan(0, 1)));
            AssertEx.Throws<ArgumentException>(() => dispatch.Gemm(new EncodedMatrixView(System.Runtime.InteropServices.MemoryMarshal.AsBytes(alias.AsSpan()), WeightEncoding.F32, 1, 8, 32), new(new float[8], 1, 8, 8), new(alias, 1, 1, 1)));
        }
    }
    private static void Quant(TestContext context)
    {
        foreach (CpuKernelDispatch dispatch in Modes()) foreach ((string name, WeightEncoding type) in new[] { ("q8_0", WeightEncoding.Q8_0), ("q4_0", WeightEncoding.Q4_0) })
        {
            byte[] encoded = File.ReadAllBytes(context.GetFixturePath($"scalar/{name}.bin")), oracle = File.ReadAllBytes(context.GetFixturePath($"scalar/{name}.f32le"));
            float[] activation = Enumerable.Range(0, 5 * 35).Select(i => (i % 27 - 13) * 0.17f).ToArray(), result = new float[5 * 7];
            dispatch.Gemm(new EncodedMatrixView(encoded, type, 4, 32, encoded.Length / 4), new(activation, 5, 32, 35), new(result, 5, 4, 7));
            for (int b = 0; b < 5; b++) for (int o = 0; o < 4; o++) { double sum = 0; for (int i = 0; i < 32; i++) sum += System.Buffers.Binary.BinaryPrimitives.ReadSingleLittleEndian(oracle.AsSpan((o * 32 + i) * 4)) * (double)activation[b * 35 + i]; Near(sum, result[b * 7 + o]); }
            long before = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 0; i < 10; i++) dispatch.Gemm(new EncodedMatrixView(encoded, type, 4, 32, encoded.Length / 4), new(activation, 5, 32, 35), new(result, 5, 4, 7));
            AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
        }
    }
    private static void MultiBlock(TestContext context)
    {
        foreach (CpuKernelDispatch dispatch in Modes()) foreach ((string name, WeightEncoding encoding) in new[] { ("q8_0", WeightEncoding.Q8_0), ("q4_0", WeightEncoding.Q4_0) })
        {
            byte[] source = File.ReadAllBytes(context.GetFixturePath($"scalar/{name}.bin")), decoded = File.ReadAllBytes(context.GetFixturePath($"scalar/{name}.f32le")); int block = source.Length / 4, stride = block * 4; byte[] weights = new byte[5 * stride];
            for (int row = 0; row < 5; row++) for (int k = 0; k < 3; k++) source.AsSpan((row + k) % 4 * block, block).CopyTo(weights.AsSpan(row * stride + k * block));
            float[] activation = Enumerable.Range(0, 7 * 99).Select(i => (i % 13 - 6) * 0.125f).ToArray(), result = new float[7 * 8];
            dispatch.Gemm(new EncodedMatrixView(weights, encoding, 5, 96, stride), new(activation, 7, 96, 99), new(result, 7, 5, 8));
            for (int row = 0; row < 7; row++) for (int o = 0; o < 5; o++)
            {
                double expected = 0; for (int k = 0; k < 96; k++) expected += System.Buffers.Binary.BinaryPrimitives.ReadSingleLittleEndian(decoded.AsSpan(((o + k / 32) % 4 * 32 + k % 32) * 4)) * (double)activation[row * 99 + k]; Near(expected, result[row * 8 + o]);
            }
        }
    }
    private static void PackedRandom(TestContext _)
    {
        Random random = new(20261209);
        foreach (WeightEncoding encoding in new[] { WeightEncoding.Q8_0, WeightEncoding.Q4_0 })
        {
            int blockBytes = encoding == WeightEncoding.Q8_0 ? 34 : 18, stride = blockBytes * 4;
            byte[] bytes = new byte[1 + 5 * stride]; random.NextBytes(bytes);
            for (int row = 0; row < 5; row++) for (int block = 0; block < 3; block++)
                System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(1 + row * stride + block * blockBytes),
                    BitConverter.HalfToUInt16Bits((Half)((row - 2) * .0625 + (block + 1) * .015625)));
            float[] x = Enumerable.Range(0, 7 * 99).Select(_ => (float)(random.NextDouble() * 2 - 1)).ToArray();
            float[] oracle = new float[7 * 8];
            // Independent scalar decoder/accumulation, including guard padding and a byte-unaligned source.
            QuantizedKernels.Gemm(new(bytes.AsSpan(1), encoding, 5, 96, stride), new(x, 7, 96, 99), new(oracle, 7, 5, 8));
            foreach (var dispatch in Modes())
            {
                float[] actual = Enumerable.Repeat(12345f, 7 * 8).ToArray();
                void Run() => dispatch.Gemm(new EncodedMatrixView(bytes.AsSpan(1), encoding, 5, 96, stride), new(x, 7, 96, 99), new(actual, 7, 5, 8));
                Run();
                for (int row = 0; row < 7; row++)
                {
                    for (int column = 0; column < 5; column++) Near(oracle[row * 8 + column], actual[row * 8 + column]);
                    for (int column = 5; column < 8; column++) AssertEx.Equal(12345f, actual[row * 8 + column]);
                }
                long before = GC.GetAllocatedBytesForCurrentThread(); for (int i = 0; i < 20; i++) Run();
                AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
                using var cancelled = new CancellationTokenSource(); cancelled.Cancel(); Array.Fill(actual, 12345f);
                AssertEx.Throws<OperationCanceledException>(() => dispatch.Gemm(new EncodedMatrixView(bytes.AsSpan(1), encoding, 5, 96, stride), new(x, 7, 96, 99), new(actual, 7, 5, 8), cancelled.Token));
                AssertEx.True(actual.All(v => v == 12345f));
            }
        }
    }
    private static IEnumerable<CpuKernelDispatch> Modes()
    {
        yield return CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        if (Avx2.IsSupported) { yield return CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Avx2, Fma = FmaMode.Disabled }); if (Fma.IsSupported) yield return CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Avx2, Fma = FmaMode.Required }); }
    }
    private static void Near(double expected, float actual) => AssertEx.True(Math.Abs(expected - actual) <= 0.00003 * Math.Max(1, Math.Abs(expected)), $"Expected {expected}, actual {actual}");

    private static void VectorDecode(TestContext _)
    {
        Console.WriteLine($"METRIC vector decoder Avx2={Avx2.IsSupported} Fma={Fma.IsSupported}; exhaustive Half patterns=65536");
        if (!Avx2.IsSupported) return;
        byte[] half = new byte[1 + 65536 * 2];
        for (int i = 0; i < 65536; i++) System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(half.AsSpan(1 + i * 2), (ushort)i);
        float[] scratch = Enumerable.Repeat(12345f, 40).ToArray();
        for (int start = 0; start < 65536; start += 32)
        {
            var decoded = Maomi.LLM.Runtime.Kernels.X86.Avx2WeightDecoder.Decode(half.AsSpan(1), WeightEncoding.F16, start, scratch.AsSpan(3, 32));
            for (int i = 0; i < 32; i++)
                AssertEx.Equal(BitConverter.SingleToInt32Bits((float)BitConverter.UInt16BitsToHalf((ushort)(start + i))), BitConverter.SingleToInt32Bits(decoded[i]));
        }
        foreach (WeightEncoding encoding in new[] { WeightEncoding.Q8_0, WeightEncoding.Q4_0 })
        foreach (ushort scale in new ushort[] { 0, 0x8000, 1, 0x8001, 0x3c00, 0xbc00, 0x7bff, 0xfbff, 0x7c00, 0xfc00, 0x7e01 })
        {
            int size = encoding == WeightEncoding.Q8_0 ? 34 : 18;
            byte[] encoded = new byte[1 + size];
            System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(encoded.AsSpan(1), scale);
            for (int pattern = 0; pattern < 256; pattern += size - 2)
            {
                for (int i = 2; i < size; i++) encoded[1 + i] = unchecked((byte)(pattern + i - 2));
                float[] expected = new float[32]; QuantizedKernels.DecodeBlock(encoded.AsSpan(1), encoding, expected);
                var decoded = Maomi.LLM.Runtime.Kernels.X86.Avx2WeightDecoder.Decode(encoded.AsSpan(1), encoding, 0, scratch.AsSpan(3, 32));
                for (int i = 0; i < 32; i++) AssertEx.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(decoded[i]));
            }
        }
        for (int i = 0; i < 3; i++) AssertEx.Equal(12345f, scratch[i]);
        for (int i = 35; i < 40; i++) AssertEx.Equal(12345f, scratch[i]);
    }
}
