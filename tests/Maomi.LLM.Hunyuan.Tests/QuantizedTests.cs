using System.Buffers.Binary;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Models.Translation;

static partial class Suite
{
    internal static void CheckQuantizedProjections()
    {
        Span<byte> encoded = stackalloc byte[2];
        for (int i = 0; i <= ushort.MaxValue; i++)
        {
            BinaryPrimitives.WriteUInt16LittleEndian(encoded, (ushort)i);
            float expectedScale = (float)BitConverter.UInt16BitsToHalf((ushort)i);
            float scale = TranslationQuant.Scale(encoded);
            Check.True(BitConverter.SingleToInt32Bits(expectedScale) == BitConverter.SingleToInt32Bits(scale) ||
                (float.IsNaN(scale) && float.IsNaN(expectedScale)), "all Half scales");
        }
        using var scheduler = new CpuScheduler(4, 0);
        var rng = new Random(882);
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        var normal = CpuKernelDispatch.Prepare();
        var noFma = CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled });
        foreach (uint type in new uint[] { 8, 12, 14 })
        foreach (var (width, rows, columns) in new[] { (1536, 1, 705), (1536, 1, 706), (2048, 1, 5), (6144, 1, 7), (1536, 60, 17),
            (2048, 129, 19), (1536, 3, 230), (2048, 1, 514), (6144, 1, 194),
            (2048, 2, 258), (6144, 3, 66), (6144, 2, 342), (2048, 3, 686), (1536, 2, 1370),
            (2048, 5, 128), (6144, 61, 10), (6144, 513, 6),
            (1536, 332, 17), (2048, 381, 10), (6144, 384, 9) })
        {
            int bytes = TranslationQuant.RowBytes(type, width);
            var packed = new byte[bytes * columns];
            rng.NextBytes(packed);
            for (int i = 0; i < packed.Length; i += type == 8 ? 34 : type == 14 ? 210 : 144)
            {
                BinaryPrimitives.WriteHalfLittleEndian(packed.AsSpan(type == 14 ? i + 208 : i),
                    i % 17 == 0 ? Half.Epsilon : (Half)(rng.NextSingle() - .5f));
                if (type == 12)
                    BinaryPrimitives.WriteHalfLittleEndian(packed.AsSpan(i + 2), (Half)rng.NextSingle());
            }
            var decoded = new float[width * columns];
            TranslationQuant.Decode(scalar, type, packed, decoded, default);
            var x = new float[width * rows];
            for (int i = 0; i < x.Length; i++) x[i] = rng.NextSingle() - .5f;
            foreach (var cpu in new[] { normal, noFma, scalar })
            {
                var projection = new QuantProjection(scheduler, 4, cpu, type);
                var expected = new float[columns * rows];
                if (!MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(decoded.AsSpan()), x, expected, rows))
                    cpu.Gemm(new ReadOnlyMatrixView(decoded, columns, width, width), new(x, rows, width, width),
                        new(expected, rows, columns, columns));
                var result = new float[expected.Length + 2];
                void Run(CancellationToken ct)
                {
                    Array.Fill(result, float.NaN);
                    projection.Run(packed, x, result.AsSpan(1, expected.Length), rows, ct);
                    Check.True(float.IsNaN(result[0]) && float.IsNaN(result[^1]), "GGUF output guards");
                    Check.True(MemoryMarshal.AsBytes(result.AsSpan(1, expected.Length)).SequenceEqual(
                        MemoryMarshal.AsBytes(expected.AsSpan())), $"GGUF bits {type}/{width}/{rows}/{cpu.Mode}/{cpu.UsesFma}");
                }
                Check.Throws<ArgumentException>(() => projection.Run(packed.AsSpan(1), x, expected, rows, default), "short blocks");
                Check.Throws<ArgumentException>(() => projection.Run(packed, x, x.AsSpan(0, expected.Length), rows, default), "aliased output");
                Run(default);
                scheduler.Execute(ct =>
                {
                    Check.Throws<OperationCanceledException>(() => Run(new(true)), "cancel before workers");
                    Run(ct);
                });
                Check.Equal(0, scheduler.ActiveCompute, "no leaked GGUF permit");
            }
        }
        CheckQuantizedGate(scheduler, normal);
        Console.WriteLine("PASS Q4_K, Q6_K and Q8_0 serial/parallel, scalar, no FMA, tails, cancellation and exact projections");
    }

    private static void CheckQuantizedGate(CpuScheduler scheduler, CpuKernelDispatch cpu)
    {
        const int columns = 6144;
        var rng = new Random(171);
        foreach (uint type in new uint[] { 8, 12 })
        foreach (var (width, reciprocal) in new[] { (1536, false), (2048, false), (2048, true) })
        {
            var projection = new QuantProjection(scheduler, 4, cpu, type);
            var pair = new QuantizedGate(scheduler, 4, projection, type);
            int bytes = TranslationQuant.RowBytes(type, width) * columns;
            var packed = new byte[2 * bytes];
            rng.NextBytes(packed);
            for (int i = 0; i < packed.Length; i += type == 8 ? 34 : 144)
            {
                BinaryPrimitives.WriteHalfLittleEndian(packed.AsSpan(i), (Half)(type == 8 ? .001f : .0002f));
                if (type == 12) BinaryPrimitives.WriteHalfLittleEndian(packed.AsSpan(i + 2), (Half).001f);
            }
            foreach (int rows in new[] { 1, 3, 332 })
            {
                if (rows == 332 && (width != 1536 || type != 12 || cpu.Mode != CpuKernelMode.Avx2)) continue;
                var x = new float[rows * width];
                for (int i = 0; i < x.Length; i++) x[i] = rng.NextSingle() - .5f;
                int length = rows * columns;
                var expected = new float[length];
                var other = new float[length];
                projection.Run(packed.AsSpan(0, bytes), x, expected, rows, default);
                projection.Run(packed.AsSpan(bytes), x, other, rows, default);
                for (int i = 0; i < length; i++)
                {
                    float value = expected[i], divisor = 1f + MathF.Exp(-value);
                    expected[i] = (reciprocal ? value * (1f / divisor) : value / divisor) * other[i];
                }

                // Adjacent workspaces also exercise PLaMo's compact gate/up layout.
                var storage = new float[2 * length + 2];
                Array.Fill(storage, float.NaN);
                bool Run(CancellationToken ct) => pair.TryRunPair(packed.AsSpan(0, bytes), packed.AsSpan(bytes), x,
                    storage.AsSpan(1, length), storage.AsSpan(1 + length, length), rows, reciprocal, ct);
                Check.True(!Run(default), "quantized gate requires a scheduler permit");
                Check.Throws<ArgumentException>(() => pair.TryRunPair(packed.AsSpan(0, bytes), packed.AsSpan(bytes + 1),
                    x, expected, other, rows, reciprocal, default), "truncated up");
                Check.Throws<ArgumentException>(() => pair.TryRunPair(packed.AsSpan(0, bytes), packed.AsSpan(bytes),
                    x, other, other, rows, reciprocal, default), "aliased gate scratch");
                Check.Throws<ArgumentException>(() => pair.TryRunPair(packed.AsSpan(0, bytes), packed.AsSpan(bytes),
                    other.AsSpan(0, x.Length), other, expected, rows, reciprocal, default), "aliased gate input");
                scheduler.Execute(ct =>
                {
                    Check.Throws<OperationCanceledException>(() => Run(new(true)), "cancel quantized gate");
                    Check.True(storage.All(float.IsNaN), "no writes before admission");
                    Check.True(Run(ct), "retry quantized gate");
                });
                Check.Equal(0, scheduler.ActiveCompute, "quantized gate permits released");
                Check.True(float.IsNaN(storage[0]) && float.IsNaN(storage[^1]), "gate scratch guards");
                Check.True(MemoryMarshal.AsBytes(storage.AsSpan(1, length)).SequenceEqual(
                    MemoryMarshal.AsBytes(expected.AsSpan())), $"quantized gate bits {type}/{width}/{rows}/{reciprocal}");
                Check.True(MemoryMarshal.AsBytes(storage.AsSpan(1 + length, length)).SequenceEqual(
                    MemoryMarshal.AsBytes(other.AsSpan())), "up bits");
            }
        }
        Console.WriteLine("PASS fused quantized gates, exact activation, cancellation, aliasing and scratch guards");
    }
}
