using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Jev.JevOS;
using V4Q4 = Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;
using KQuant = Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsQuant;

namespace Maomi.LLM.JevOS.Tests;

internal static class QuantTests
{
    internal static void Run(bool measure)
    {
        var cpu = CpuKernelDispatch.Prepare();
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        var separate = CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled });
        var rng = new Random(4242);
        if (measure)
        {
            CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
            if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
                Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
            Console.WriteLine("encoding,width,columns,round,mode,ms");
        }
        foreach (int width in new[] { 1536, 2048, 4608 })
        {
            foreach (uint encoding in new uint[] { 12, 14 })
            {
                var src = new byte[KQuant.RowBytes(encoding, width) * 4];
                rng.NextBytes(src);
                int block = encoding == 12 ? 144 : 210;
                for (int i = 0; i < src.Length; i += block)
                {
                    BinaryPrimitives.WriteHalfLittleEndian(src.AsSpan(i + (encoding == 12 ? 0 : 208)), (Half)(rng.NextDouble() - .5));
                    if (encoding == 12) BinaryPrimitives.WriteHalfLittleEndian(src.AsSpan(i + 2), (Half)rng.NextDouble());
                }
                // Exercise exact dequantization at signed zero, the subnormal
                // boundary, and the largest finite Half with full 6-bit factors.
                ReadOnlySpan<ushort> scales = [0, 0x8000, 1, 0x8001, 0x03ff, 0x0400, 0x7bff, 0xfbff];
                for (int i = 0; i < scales.Length; i++)
                {
                    var data = src.AsSpan(i * block, block);
                    BinaryPrimitives.WriteUInt16LittleEndian(data[(encoding == 12 ? 0 : 208)..], scales[i]);
                    if (encoding == 12)
                    {
                        BinaryPrimitives.WriteUInt16LittleEndian(data[2..], scales[scales.Length - 1 - i]);
                        data[4..16].Fill(0xff);
                    }
                }
                var gold = new float[width * 4];
                var actual = new float[width * 4];
                Decode(scalar, encoding, src, gold, default);
                long allocated = GC.GetAllocatedBytesForCurrentThread();
                Decode(cpu, encoding, src, actual, default);
                if (allocated != GC.GetAllocatedBytesForCurrentThread() || !Equal(gold, actual))
                    throw new InvalidDataException($"K-quant {encoding} panel mismatch or allocation.");
                Decode(separate, encoding, src, actual, default);
                if (!Equal(gold, actual)) throw new InvalidDataException($"K-quant {encoding} non-FMA panel mismatch.");
                try { Decode(cpu, encoding, src.AsSpan(1), actual, default); throw new InvalidDataException("Short panel."); }
                catch (ArgumentException) { }
                try { Decode(cpu, encoding, src, actual, new(true)); throw new InvalidDataException("Cancellation."); }
                catch (OperationCanceledException) { }
            }
            if (!cpu.UsesFma) continue;
            foreach (uint type in new uint[] { 8, 12 })
            {
                int columns = measure ? 1536 : 8;
                int stride = type == 8 ? JevOsQuant.RowBytes(width) : KQuant.RowBytes(type, width);
                var weights = new byte[stride * columns];
                rng.NextBytes(weights);
                for (int i = 0; i < weights.Length; i += type == 8 ? 34 : 144)
                {
                    BinaryPrimitives.WriteHalfLittleEndian(weights.AsSpan(i), (Half)(rng.NextDouble() - .5));
                    if (type == 12) BinaryPrimitives.WriteHalfLittleEndian(weights.AsSpan(i + 2), (Half)rng.NextDouble());
                }
                var input = Enumerable.Range(0, width).Select(_ => rng.NextSingle() - .5f).ToArray();
                if (type == 12 && !measure) CheckInt8Packing(scalar, weights, input);
                var panel = new float[4 * width];
                var reference = new float[columns];
                var output = new float[columns];
                void Project(bool direct)
                {
                    if (direct)
                    {
                        bool projected = type == 8
                            ? JevOsQ8.TrySingle(cpu, weights, input, output, columns, default)
                            : KQuant.TrySingle(cpu, weights, input, output, columns, default);
                        if (!projected) throw new InvalidDataException("Single-row dispatch failed.");
                        return;
                    }
                    for (int c = 0; c < columns; c += 4)
                    {
                        Decode(cpu, type, weights.AsSpan(c * stride, stride * 4), panel, default);
                        if (!MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(panel.AsSpan()), input, reference.AsSpan(c, 4), 1))
                            throw new InvalidDataException();
                    }
                }
                Project(false);
                Project(true);
                if (!Equal(reference, output)) throw new InvalidDataException("Single-row projection mismatch.");
                if (!measure) continue;
                for (int r = 1; r <= 12; r++)
                for (int m = 0; m < 2; m++)
                {
                    bool direct = (r + m) % 2 == 0;
                    long start = Stopwatch.GetTimestamp();
                    for (int i = 0; i < 8; i++) Project(direct);
                    double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds / 8;
                    Console.WriteLine($"{type},{width},{columns},{r},{(direct ? "direct" : "panel")},{ms:F5}");
                }
            }
        }
        if (!measure) Console.WriteLine("PASS mixed K-quant panels and single-row Q8/Q4 projections.");
    }

    private static void CheckInt8Packing(CpuKernelDispatch scalar, byte[] weights, float[] input)
    {
        int width = input.Length;
        var gold = new float[8 * width];
        Decode(scalar, 12, weights, gold, default);
        var panel = new byte[width / 32 * V4Q4.JevOsQ4Packing.GroupBytes];
        V4Q4.JevOsQ4Packing.Pack(weights, panel, width, default);

        var inPlace = input.ToArray();
        var encoded = MemoryMarshal.AsBytes(inPlace.AsSpan());
        V4Q4.JevOsActivations.Pack(inPlace, encoded, default);
        for (int group = 0; group < width / 32; group++)
        {
            var packed = panel.AsSpan(group * V4Q4.JevOsQ4Packing.GroupBytes);
            var activation = encoded[(group * V4Q4.JevOsActivations.GroupBytes)..];
            float maximum = 0;
            for (int i = 0; i < 32; i++) maximum = Math.Max(maximum, Math.Abs(input[group * 32 + i]));
            float scale = maximum / 127;
            int sum = 0;
            for (int i = 0; i < 32; i++)
            {
                int q = (int)MathF.Round(input[group * 32 + i] / scale);
                if (q != (sbyte)activation[i]) throw new InvalidDataException("INT8 activation lane order.");
                sum += q;
                for (int col = 0; col < 8; col++)
                {
                    byte code = packed[i / 4 * 32 + col * 4 + i % 4];
                    float factor = BitConverter.ToSingle(packed[(256 + col * 4)..]);
                    float minimum = BitConverter.ToSingle(packed[(288 + col * 4)..]);
                    if (code * factor - minimum != gold[col * width + group * 32 + i])
                        throw new InvalidDataException("Transposed Q4_K panel differs from scalar decode.");
                }
            }
            if (BitConverter.ToSingle(activation[32..]) != scale || BitConverter.ToSingle(activation[36..]) != sum * scale)
                throw new InvalidDataException("Q4_K minimum must use the reconstructed activation sum.");
        }
    }

    private static void Decode(CpuKernelDispatch cpu, uint type, ReadOnlySpan<byte> source, Span<float> destination, CancellationToken token)
    {
        switch (type)
        {
            case 8: JevOsQ8.Decode(cpu, source, destination, token); break;
            case 12: KQuant.Decode<KQuant.Q4K>(cpu, source, destination, token); break;
            case 14: KQuant.Decode<KQuant.Q6K>(cpu, source, destination, token); break;
            default: throw new ArgumentOutOfRangeException(nameof(type));
        }
    }

    private static bool Equal(Span<float> a, Span<float> b) =>
        MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));
}
