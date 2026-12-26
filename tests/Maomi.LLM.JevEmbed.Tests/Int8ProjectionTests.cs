#if NET10_0_OR_GREATER
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class Int8ProjectionTests
{
    private const int Group = 128, PackedBytes = Group + sizeof(float);
    internal static bool Supported => AvxVnni.IsSupported && Avx2.IsSupported && Fma.IsSupported;

    // Keep the reference signed and in the original matrix order. Only the kernel
    // shifts weights by 128 and has to undo that shift in the dot product.
    private static float QuantizeScalar(ReadOnlySpan<float> source, Span<sbyte> target)
    {
        float max = 0;
        foreach (float value in source) max = MathF.Max(max, MathF.Abs(value));
        float scale = max / 127f;
        for (int i = 0; i < source.Length; i++)
            target[i] = scale == 0 ? (sbyte)0 : (sbyte)Math.Clamp(MathF.Round(source[i] / scale), -127f, 127f);
        return scale;
    }

    internal static void Quantization()
    {
        float[] ties = [-127, -126.5f, -3.5f, -2.5f, -.5f, 0, .5f, 1.5f, 2.5f, 126.5f, 127];
        var source = new float[Group];
        var expected = new sbyte[Group];
        var actual = new byte[Group + 1];
        foreach (float fill in new[] { 0f, 127f, -127f, float.MaxValue, -float.MaxValue, float.Epsilon, .25f })
        {
            Array.Fill(source, fill);
            if (fill == .25f) ties.CopyTo(source, Group - ties.Length);
            float scale = QuantizeScalar(source, expected);
            int correction = -128 * expected.Sum(x => (int)x);
            foreach (bool activation in new[] { false, true })
            {
                Array.Fill(actual, (byte)0xCC);
                float result = JevInt8Projection.Quantize(source, actual, activation, out int bias);
                Program.Require(result == scale && bias == (activation ? correction : 0),
                    $"Wrong INT8 scale or shift correction for {fill}, activation={activation}.");
                var encoded = expected.Select(x => unchecked((byte)(x + (activation ? 0 : 128)))).ToArray();
                Program.Require(actual[^1] == 0xCC && actual.AsSpan(0, Group).SequenceEqual(encoded),
                    $"Wrong INT8 bytes for {fill}, activation={activation}.");
            }
        }
    }

    private static float[] Reference(float[] weights, float[] input, int rows, int width, int columns)
    {
        static (sbyte[] Bytes, float[] Scales) QuantizeMatrix(float[] values)
        {
            var bytes = new sbyte[values.Length];
            var scales = new float[values.Length / Group];
            for (int i = 0; i < values.Length; i += Group)
                scales[i / Group] = QuantizeScalar(values.AsSpan(i, Group), bytes.AsSpan(i, Group));
            return (bytes, scales);
        }

        var w = QuantizeMatrix(weights);
        var x = QuantizeMatrix(input);
        var output = new float[rows * columns];
        for (int r = 0; r < rows; r++)
        for (int c = 0; c < columns; c++)
        {
            float sum = 0;
            for (int k = 0; k < width; k += Group)
            {
                int a = r * width + k, b = c * width + k, dot = 0;
                for (int i = 0; i < Group; i++) dot += x.Bytes[a + i] * w.Bytes[b + i];
                sum = MathF.FusedMultiplyAdd(dot * x.Scales[a / Group], w.Scales[b / Group], sum);
            }
            output[r * columns + c] = sum;
        }
        return output;
    }

    internal static void Projection()
    {
        using var scheduler = new CpuScheduler(4, 0);
        var kernel = new JevInt8Projection(scheduler);
        var random = new Random(739);
        float[] Data(int size)
        {
            var values = new float[size];
            for (int i = 0; i < size; i++) values[i] = random.NextSingle() - .5f;
            values.AsSpan(0, Group).Fill(1);
            values.AsSpan(Group, Group).Fill(-2);
            values.AsSpan(Group * 2, Group).Clear();
            return values;
        }

        // Five panels split unevenly across four workers. The last two cases
        // exceed TryRun's threshold even after compressing each input group to 34 floats.
        const int columns = 80;
        foreach (var (width, rows) in new[] { (896, 1), (1024, 2), (3072, 3), (896, 4), (1024, 5),
            (896, 6), (896, 7), (1024, 8), (896, 9), (1024, 10), (1024, 11), (896, 12),
            (4864, 43), (896, 224) })
        {
            var weights = Data(width * columns);
            var input = Data(rows * width);
            var packed = new byte[weights.Length / Group * PackedBytes];
            var cancelled = new CancellationToken(true);
            Program.Throws<OperationCanceledException>(() => JevInt8Projection.Pack(weights, packed, width, cancelled));
            Program.Require(packed.All(b => b == 0), "Cancelled INT8 pack wrote a panel.");
            JevInt8Projection.Pack(weights, packed, width, default);
            CheckPackedBytes(weights, packed, width);
            var expected = Reference(weights, input, rows, width, columns);
            var scratch = new byte[rows * width / Group * JevInt8Projection.Activation];
            var up = new byte[packed.Length];
            JevInt8Projection.Pack(Data(weights.Length), up, width, default);
            var split = expected.ToArray();
            kernel.Project(up, input, split, scratch, rows, width, columns, true, default);
            var paired = new float[split.Length];
            scheduler.Execute(ct => kernel.Project(packed, input, paired, scratch, rows, width, columns, false, ct, up));
            Program.Require(SameBits(split, paired),
                "Reusing the quantized input changed gate or up projection.");
            foreach (bool fold in new[] { false, true })
            {
                var gate = new float[expected.Length];
                for (int i = 0; i < gate.Length; i++) gate[i] = fold ? (i % 33 - 16) * .5f : float.NaN;
                var actual = new float[gate.Length + 2];
                actual[0] = actual[^1] = -987;
                gate.CopyTo(actual, 1);
                void Project(CancellationToken token) => kernel.Project(packed, input, actual.AsSpan(1, gate.Length),
                    scratch, rows, width, columns, fold, token);
                Program.Throws<OperationCanceledException>(() => scheduler.Execute(_ => Project(cancelled)));
                Program.Require(actual.AsSpan(1, gate.Length).SequenceEqual(gate) && scheduler.ActiveCompute == 0,
                    "Cancelled INT8 projection wrote output or leaked a CPU permit.");
                scheduler.Execute(Project);
                var serial = gate.ToArray();
                kernel.Project(packed, input, serial, scratch, rows, width, columns, fold, default);
                Program.Require(actual[0] == -987 && actual[^1] == -987 && scheduler.ActiveCompute == 0,
                    "INT8 projection wrote past the output or leaked a CPU permit.");
                Program.Require(SameBits(actual.AsSpan(1, gate.Length), serial), "INT8 worker results differ.");
                if (!fold)
                {
                    Program.Require(SameBits(serial, expected), $"INT8 reference differs at {rows}x{width}.");
                    continue;
                }
                for (int i = 0; i < expected.Length; i++)
                {
                    double value = expected[i] * (gate[i] / (1 + Math.Exp(-gate[i])));
                    double tolerance = 2e-6 * Math.Max(1, Math.Abs(value));
                    if (!(Math.Abs(actual[i + 1] - value) <= tolerance))
                        throw new InvalidOperationException($"INT8 {rows}x{width}, fold={fold}, index {i}: {actual[i + 1]} vs {value}.");
                }
            }
        }
        foreach (int width in new[] { 3072, 4864 })
            CheckDownBlocks(kernel, scheduler, width, Data);
    }

    private static bool SameBits(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected) =>
        MemoryMarshal.AsBytes(actual).SequenceEqual(MemoryMarshal.AsBytes(expected));

    private static void CheckDownBlocks(JevInt8Projection kernel, CpuScheduler scheduler, int width, Func<int, float[]> data)
    {
        const int maxRows = 601;
        int columns = width == 3072 ? 80 : 16, guard = 5 * columns;
        var input = data(maxRows * width);
        var packed = new byte[columns * width / Group * PackedBytes];
        JevInt8Projection.Pack(data(columns * width), packed, width, default);
        var scratch = new byte[maxRows * width / Group * JevInt8Projection.Activation];
        var reference = new float[maxRows * columns + guard];
        var actual = new float[maxRows * columns + 2 * guard];
        void Project(int start, int rows, Span<float> output) => kernel.Project(packed,
            input.AsSpan(start * width, rows * width), output[..(rows * columns)], scratch,
            rows, width, columns, false, default);

        // Two calls below the blocking threshold provide a reference for every prefix.
        Project(0, 300, reference);
        Project(300, maxRows - 300, reference.AsSpan(300 * columns));
        foreach (int rows in new[] { 511, 512, 599, 600, 601 })
        {
            // Five 120-row blocks end at 600. Guard all five unused rows of a six-row tile.
            Array.Fill(actual, -987f);
            Project(0, rows, actual.AsSpan(guard));
            int length = rows * columns;
            Program.Require(SameBits(actual.AsSpan(guard, length), reference.AsSpan(0, length)) &&
                !actual.AsSpan(0, guard).ContainsAnyExcept(-987f) &&
                !actual.AsSpan(guard + length).ContainsAnyExcept(-987f),
                $"INT8 down projection or guard changed at {rows}x{width}.");
        }
        if (columns == 80)
        {
            Array.Fill(actual, -987f);
            int length = maxRows * columns;
            scheduler.Execute(ct => kernel.Project(packed, input, actual.AsSpan(guard, length), scratch,
                maxRows, width, columns, false, ct));
            Program.Require(SameBits(actual.AsSpan(guard, length), reference.AsSpan(0, length)) &&
                !actual.AsSpan(0, guard).ContainsAnyExcept(-987f) &&
                !actual.AsSpan(guard + length).ContainsAnyExcept(-987f) && scheduler.ActiveCompute == 0,
                "Partitioned INT8 down projection changed its output or guard.");
        }
    }

    private static void CheckPackedBytes(float[] weights, byte[] packed, int width)
    {
        // Reference the original lane-major scatter, independent of AVX transpose.
        Span<sbyte> group = stackalloc sbyte[Group];
        for (int col = 0; col < weights.Length / width; col++)
        for (int k = 0; k < width; k += Group)
        {
            float scale = QuantizeScalar(weights.AsSpan(col * width + k, Group), group);
            int panel = ((col & ~15) * width + k * 16) / Group * PackedBytes;
            int lane = col % 16 * 4;
            Program.Require(BitConverter.ToSingle(packed, panel + Group * 16 + lane) == scale, "Wrong packed scale.");
            for (int i = 0; i < Group; i++)
                Program.Require(packed[panel + i / 4 * 64 + lane + i % 4] == group[i] + 128, "Wrong packed byte.");
        }
    }

    internal static void Validation()
    {
        using var scheduler = new CpuScheduler(4, 0);
        var kernel = new JevInt8Projection(scheduler);
        const int width = 896, columns = 16;
        var weights = new float[width * columns];
        var packed = new byte[weights.Length / Group * PackedBytes];
        var input = new float[width];
        var output = new float[columns];
        var scratch = new byte[width / Group * JevInt8Projection.Activation];
        Array.Fill(output, -987f);
        Program.Throws<ArgumentException>(() => JevInt8Projection.Quantize(input.AsSpan(0, Group - 1), packed, true, out _));
        Program.Throws<ArgumentException>(() => JevInt8Projection.Quantize(input.AsSpan(0, Group), packed.AsSpan(0, Group - 1), false, out _));
        Program.Throws<ArgumentException>(() => JevInt8Projection.Pack(weights, packed, 0, default));
        Program.Throws<ArgumentException>(() => JevInt8Projection.Pack(weights, packed, width / 2, default));
        Program.Throws<ArgumentException>(() => JevInt8Projection.Pack(weights, packed, width * 2, default));
        Program.Throws<ArgumentException>(() => JevInt8Projection.Pack(weights, packed.AsSpan(1), width, default));
        Program.Throws<ArgumentException>(() => JevInt8Projection.Pack(weights,
            MemoryMarshal.AsBytes(weights.AsSpan())[..packed.Length], width, default));
        JevInt8Projection.Pack(weights, packed, width, default);
        // Keep every buffer the right length so only the shape itself is invalid.
        foreach (var (rows, size, count) in new[] { (0, width, columns), (1025, width, columns), (1, 2048, columns), (1, width, 17) })
            Program.Throws<ArgumentException>(() => kernel.Project(new byte[size / Group * count * PackedBytes],
                new float[rows * size], new float[rows * count], new byte[rows * size / Group * JevInt8Projection.Activation], rows, size, count, false, default));
        Program.Throws<ArgumentException>(() => kernel.Project(packed.AsSpan(1), input, output, scratch, 1, width, columns, false, default));
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input, output, scratch, 1, width, columns, false, default, packed.AsSpan(1)));
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input, output, scratch, 1, width, columns, true, default, packed));
        var up = new byte[packed.Length];
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input, output, up, 1, width, columns, false, default, up));
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input,
            MemoryMarshal.Cast<byte, float>(up.AsSpan())[..columns], scratch, 1, width, columns, false, default, up));
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input.AsSpan(1), output, scratch, 1, width, columns, false, default));
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input, output.AsSpan(1), scratch, 1, width, columns, false, default));
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input, input.AsSpan(0, columns), scratch, 1, width, columns, false, default));
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input,
            MemoryMarshal.Cast<byte, float>(packed.AsSpan())[..columns], scratch, 1, width, columns, false, default));
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input, output, scratch.AsSpan(1), 1, width, columns, false, default));
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input, output, packed, 1, width, columns, false, default));
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input, output,
            MemoryMarshal.AsBytes(input.AsSpan()), 1, width, columns, false, default));
        Program.Throws<ArgumentException>(() => kernel.Project(packed, input,
            MemoryMarshal.Cast<byte, float>(scratch.AsSpan())[..columns], scratch, 1, width, columns, false, default));
        void Project() => kernel.Project(packed, input, output, scratch, 1, width, columns, false, default);
        foreach (float invalid in new[] { float.NaN, float.PositiveInfinity, float.NegativeInfinity })
        {
            input[^1] = invalid;
            Program.Throws<ArithmeticException>(Project);
        }
        Program.Require(output.All(v => v == -987), "Rejected INT8 inputs changed the output.");
        input[^1] = 1;
        Project();
        Program.Require(output.All(v => v == 0), "INT8 retry failed after invalid activations.");
    }
}
#endif
