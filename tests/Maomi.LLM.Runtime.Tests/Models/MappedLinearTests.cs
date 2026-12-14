using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Models.Translation;
using Maomi.LLM.Runtime.Models.Translation.Marian;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class MappedLinearTests
{
    private static void CheckHeadValues()
    {
        var random = new Random(1806);
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        var cpu = CpuKernelDispatch.Prepare();
        foreach (int width in new[] { 7, 35, 128, 256 })
        foreach (int tokens in new[] { 1, 9, 65 })
        {
            int stride = 2 * width;
            float[] values = Enumerable.Range(0, stride * (tokens - 1) + width).Select(_ => random.NextSingle() - .5f).ToArray();
            float[] weights = Enumerable.Range(0, tokens).Select(_ => random.NextSingle()).ToArray();
            double denominator = weights.Sum(x => (double)x);
            float[] expected = new float[width], actual = new float[width];
            HeadValues.Reduce(scalar, values, stride, weights, denominator, expected, default);
            HeadValues.Reduce(cpu, values, stride, weights, denominator, actual, default);
            AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));
            AssertEx.Throws<OperationCanceledException>(() => HeadValues.Reduce(cpu, values, stride, weights, denominator, actual, new(true)));
            AssertEx.Throws<ArgumentException>(() => HeadValues.Reduce(cpu, values.AsSpan(1), stride, weights, denominator, actual, default));
            AssertEx.Throws<ArgumentException>(() => HeadValues.Reduce(cpu, values, stride, weights, denominator, values.AsSpan(0, width), default));
        }
    }

    private static void CheckMarianF16()
    {
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        float[] untouched = [1, 2, 3, 4];
        AssertEx.True(!MarianF16.TryProject(scalar, new byte[4096], new float[512], untouched, 1, default));
        AssertEx.True(untouched.SequenceEqual(new float[] { 1, 2, 3, 4 }));
        if (CpuKernelDispatch.Prepare().Mode != CpuKernelMode.Avx2) return;

        // Include signed zero, the entire subnormal interval and both signs
        // of all nonfinite encodings. Validate the last lane of a panel too.
        var bits = new ushort[65536];
        var decoded = new float[bits.Length];
        for (int i = 0; i < bits.Length; i++)
            bits[i] = (ushort)((i & 0x7c00) == 0x7c00 ? 0 : i);
        MarianF16.ExpandPanel(bits, decoded);
        for (int i = 0; i < bits.Length; i++)
            AssertEx.Equal(BitConverter.SingleToInt32Bits((float)BitConverter.UInt16BitsToHalf(bits[i])),
                BitConverter.SingleToInt32Bits(decoded[i]));
        var block = new ushort[8];
        for (int i = 0; i < bits.Length; i++)
        {
            if ((i & 0x7c00) != 0x7c00) continue;
            block[^1] = (ushort)i;
            var error = AssertEx.Throws<EngineException>(() => MarianF16.ExpandPanel(block, decoded.AsSpan(0, 8)));
            AssertEx.Equal(EngineError.InvalidModelSchema, error.Code);
        }

        var random = new Random(4713);
        foreach (var fma in new[] { FmaMode.Disabled, FmaMode.Auto })
        foreach (int width in new[] { 512, 2048 })
        foreach (int rows in new[] { 1, 2, 3, 7, 64 })
        {
            var cpu = CpuKernelDispatch.Prepare(new() { Fma = fma });
            const int columns = 9;
            byte[] weights = new byte[columns * width * 2];
            random.NextBytes(weights);
            var raw = MemoryMarshal.Cast<byte, ushort>(weights.AsSpan());
            for (int i = 0; i < raw.Length; i++)
                if ((raw[i] & 0x7c00) == 0x7c00) raw[i] = 0x8001;
            var input = Enumerable.Range(0, rows * width).Select(_ => random.NextSingle() - .5f).ToArray();
            float[] expected = new float[rows * columns], actual = new float[rows * columns];
            AssertEx.True(MappedLinear.TryEncoded(cpu, WeightEncoding.F16, weights, input, expected, rows));
            AssertEx.True(MarianF16.TryProject(cpu, weights, input, actual, rows, default));
            AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));
            long start = GC.GetAllocatedBytesForCurrentThread();
            MarianF16.TryProject(cpu, weights, input, actual, rows, default);
            AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - start);
            AssertEx.Throws<ArgumentException>(() => MarianF16.TryProject(cpu, weights.AsSpan(1), input, actual, rows, default));
            AssertEx.Throws<ArgumentException>(() => MarianF16.TryProject(cpu, weights, input, input.AsSpan(0, actual.Length), rows, default));
            AssertEx.Throws<ArgumentException>(() => MarianF16.TryProject(cpu, weights, input,
                MemoryMarshal.Cast<byte, float>(weights.AsSpan())[..actual.Length], rows, default));
            AssertEx.Throws<OperationCanceledException>(() => MarianF16.TryProject(cpu, weights, input, actual, rows, new(true)));
            // Nonfinite values in either column of a pair and in the odd tail.
            foreach (int column in new[] { 0, 1, columns - 1 })
            {
                int last = (column + 1) * width - 1;
                raw[last] = 0xfc00;
                var error = AssertEx.Throws<EngineException>(() => MarianF16.TryProject(cpu, weights, input, actual, rows, default));
                AssertEx.Equal(EngineError.InvalidModelSchema, error.Code);
                raw[last] = 0;
            }
        }
    }

    private static void CheckMarianQ8()
    {
        var random = new Random(4712);
        foreach (int size in new[] { 512, 2048 })
        foreach (var policy in new[] { new CpuKernelOptions(), new() { Fma = FmaMode.Disabled }, new() { Mode = CpuKernelMode.Scalar } })
        {
            var cpu = CpuKernelDispatch.Prepare(policy);
            int stride = size / 32 * 34;
            byte[] weights = new byte[stride * 9];
            random.NextBytes(weights);
            var bits = MemoryMarshal.Cast<byte, ushort>(weights.AsSpan());
            for (int i = 0; i < bits.Length; i += 17)
                if ((bits[i] & 0x7c00) == 0x7c00) bits[i] = 1;
            bits[0] = 0x8001;
            var x = Enumerable.Range(0, size).Select(i => random.NextSingle() - .5f).ToArray();
            float[] expected = new float[9], actual = Enumerable.Repeat(float.NaN, 9).ToArray();
            cpu.Gemm(new EncodedMatrixView(weights, WeightEncoding.Q8_0, 9, size, stride),
                new(x, 1, size, size), new(expected, 1, 9, 9));
            bool used = MarianQ8.TryProject(cpu, weights, x, actual, default);
            AssertEx.Equal(cpu.Mode == CpuKernelMode.Avx2, used);
            if (used)
            {
                AssertEx.True(MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())));
                AssertEx.Throws<OperationCanceledException>(() => MarianQ8.TryProject(cpu, weights, x, actual, new(true)));
            }
            else AssertEx.True(actual.All(float.IsNaN));
        }
    }

    internal static void Parity(TestContext _)
    {
        CheckHeadValues();
        CheckMarianQ8();
        CheckMarianF16();
        var random = new Random(4711);
        foreach (var fma in new[] { FmaMode.Disabled, FmaMode.Auto })
        foreach (int rows in new[] { 1, 2, 3, 5, 7 })
        {
            var cpu = CpuKernelDispatch.Prepare(new() { Fma = fma });
            const int width = 544, cols = 7;
            float[] Floats(int count) => Enumerable.Range(0, count).Select(i => random.NextSingle() - 0.5f).ToArray();
            var input = Floats(rows * width);
            var actual = new float[rows * cols];
            var expected = new float[actual.Length];
            void Check(bool used, string label)
            {
                AssertEx.Equal(cpu.Mode == CpuKernelMode.Avx2, used);
                if (used)
                    for (int i = 0; i < actual.Length; i++)
                        AssertEx.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(actual[i]),
                            $"{label} fma={fma} rows={rows} #{i}: expected {expected[i]:R} got {actual[i]:R}");
                else
                    AssertEx.True(actual.All(float.IsNaN));
            }
            foreach (var format in new[] { WeightEncoding.F32, WeightEncoding.F16, WeightEncoding.Q8_0 })
            {
                int stride = format == WeightEncoding.F32 ? width * 4 : format == WeightEncoding.F16 ? width * 2 : width / 32 * 34;
                byte[] w = new byte[cols * stride];
                random.NextBytes(w);
                if (format == WeightEncoding.F32)
                    Floats(cols * width).CopyTo(MemoryMarshal.Cast<byte, float>(w.AsSpan()));
                else
                {
                    var bits = MemoryMarshal.Cast<byte, ushort>(w.AsSpan());
                    for (int i = 0; i < bits.Length; i += format == WeightEncoding.F16 ? 1 : 17)
                        if ((bits[i] & 0x7c00) == 0x7c00) bits[i] = 1;
                    bits[0] = 0x8001;
                }
                cpu.Gemm(new EncodedMatrixView(w, format, cols, width, stride), new(input, rows, width, width),
                    new(expected, rows, cols, cols));
                Array.Fill(actual, float.NaN);
                Check(MappedLinear.TryEncoded(cpu, format, w, input, actual, rows), format.ToString());
                if (format == WeightEncoding.F32)
                {
                    int pitch = cols + 5;
                    var padded = Enumerable.Repeat(-11f, pitch * rows).ToArray();
                    if (MappedLinear.TryFloat32(cpu, w, input, padded, rows, pitch))
                    {
                        for (int row = 0; row < rows; row++)
                        {
                            AssertEx.True(padded.AsSpan(row * pitch, cols).SequenceEqual(expected.AsSpan(row * cols, cols)));
                            AssertEx.True(!padded.AsSpan(row * pitch + cols, pitch - cols).ContainsAnyExcept(-11f));
                        }
                    }
                }
            }
            var bf16 = Floats(cols * width).Select(x => (ushort)(BitConverter.SingleToUInt32Bits(x) >> 16)).ToArray();
            ReadOnlySpan<byte> bytes = MemoryMarshal.AsBytes(bf16.AsSpan());
            var decoded = new float[cols * width];
            BFloat16Kernels.Decode(bytes, decoded);
            foreach (bool segmented in new[] { false, true })
            {
                int step = segmented ? 256 : width;
                var sums = new double[expected.Length];
                for (int k = 0; k < width; k += step)
                {
                    int count = Math.Min(step, width - k);
                    cpu.Gemm(new ReadOnlyMatrixView(decoded.AsSpan(k), cols, count, width),
                        new(input.AsSpan(k), rows, count, width), new(expected, rows, cols, cols));
                    for (int i = 0; i < expected.Length; i++) sums[i] += expected[i];
                }
                for (int i = 0; i < expected.Length; i++) expected[i] = (float)sums[i];
                Array.Fill(actual, float.NaN);
                Check(MappedLinear.TryBFloat16(cpu, bytes, input, actual, rows, segmented), $"BF16/{segmented}");
            }
        }
    }

    internal static void HalfValues(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare();
        const int rows = 8, columns = 65536 / rows;
        var words = new ushort[65536];
        for (int i = 0; i < words.Length; i++) words[i] = (ushort)(((i & 0x7c00) == 0x7c00) ? 0 : i);
        var input = new float[rows * rows];
        for (int r = 0; r < rows; r++) input[r * rows + r] = 1;
        var output = new float[rows * columns];
        bool used = MappedLinear.TryEncoded(cpu, WeightEncoding.F16, MemoryMarshal.AsBytes(words.AsSpan()), input, output, rows);
        AssertEx.Equal(cpu.Mode == CpuKernelMode.Avx2, used);
        if (!used) return;
        for (int i = 0; i < words.Length; i++)
            AssertEx.Equal((float)BitConverter.UInt16BitsToHalf(words[i]), output[i % rows * columns + i / rows]);
    }

    internal static void Guards(TestContext _)
    {
        var cpu = CpuKernelDispatch.Prepare();
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        byte[] weights = new byte[4 * 32 * 4];
        float[] input = new float[32 * 3], output = Enumerable.Repeat(-1f, 12).ToArray();
        AssertEx.True(!MappedLinear.TryFloat32(scalar, weights, input, output, 3));
        AssertEx.True(!MappedLinear.TryFloat32(cpu, new byte[4 * 31 * 4], new float[31 * 3], output, 3));
        AssertEx.Throws<OperationCanceledException>(() => MappedLinear.TryFloat32(cpu, weights, input, output, 3, new CancellationToken(true)));
        AssertEx.Throws<ArgumentException>(() => MappedLinear.TryFloat32(cpu, weights, input, input.AsSpan(2, 12), 3));
        AssertEx.Throws<ArgumentException>(() => MappedLinear.TryFloat32(cpu, weights, input, MemoryMarshal.Cast<byte, float>(weights.AsSpan())[..12], 3));
        AssertEx.Throws<ArgumentException>(() => MappedLinear.TryFloat32(cpu, weights, input, output, 3, 3));
        AssertEx.Throws<ArgumentException>(() => MappedLinear.TryFloat32(cpu, weights, input, output, 3, 5));
        AssertEx.Throws<ArgumentException>(() => MappedLinear.TryBFloat16(cpu, weights, input, output, 3, true));
        AssertEx.True(output.All(x => x == -1));
        void Run()
        {
            MappedLinear.TryFloat32(cpu, weights, input, output, 3);
            MappedLinear.TryEncoded(cpu, WeightEncoding.F16, weights.AsSpan(0, 256), input, output, 3);
            MappedLinear.TryEncoded(cpu, WeightEncoding.Q8_0, weights.AsSpan(0, 136), input, output, 3);
            MappedLinear.TryBFloat16(cpu, weights.AsSpan(0, 256), input, output, 3, true);
        }
        for (int n = 0; n < 8; n++) Run();
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int n = 0; n < 32; n++) Run();
        AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
    }
}
