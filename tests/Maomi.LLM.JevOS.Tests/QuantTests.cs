using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Jev.JevOS;

namespace Maomi.LLM.JevOS.Tests;

internal static class QuantTests
{
    internal static void Run(bool measure)
    {
        var cpu = CpuKernelDispatch.Prepare();
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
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
                var src = new byte[JevOsQuant.RowBytes(encoding, width) * 4];
                rng.NextBytes(src);
                int block = encoding == 12 ? 144 : 210;
                for (int i = 0; i < src.Length; i += block)
                {
                    BinaryPrimitives.WriteHalfLittleEndian(src.AsSpan(i + (encoding == 12 ? 0 : 208)), (Half)(rng.NextDouble() - .5));
                    if (encoding == 12) BinaryPrimitives.WriteHalfLittleEndian(src.AsSpan(i + 2), (Half)rng.NextDouble());
                }
                var gold = new float[width * 4];
                var actual = new float[width * 4];
                JevOsQuant.Decode(scalar, encoding, src, gold, default);
                long allocated = GC.GetAllocatedBytesForCurrentThread();
                JevOsQuant.Decode(cpu, encoding, src, actual, default);
                if (allocated != GC.GetAllocatedBytesForCurrentThread() || !Equal(gold, actual))
                    throw new InvalidDataException($"K-quant {encoding} panel mismatch or allocation.");
                try { JevOsQuant.Decode(cpu, encoding, src.AsSpan(1), actual, default); throw new InvalidDataException("Short panel."); }
                catch (ArgumentException) { }
                try { JevOsQuant.Decode(cpu, encoding, src, actual, new(true)); throw new InvalidDataException("Cancellation."); }
                catch (OperationCanceledException) { }
            }
            if (!cpu.UsesFma) continue;
            foreach (uint type in new uint[] { 8, 12 })
            {
                int columns = measure ? 1536 : 8;
                int stride = JevOsQuant.RowBytes(type, width);
                var weights = new byte[stride * columns];
                rng.NextBytes(weights);
                for (int i = 0; i < weights.Length; i += type == 8 ? 34 : 144)
                {
                    BinaryPrimitives.WriteHalfLittleEndian(weights.AsSpan(i), (Half)(rng.NextDouble() - .5));
                    if (type == 12) BinaryPrimitives.WriteHalfLittleEndian(weights.AsSpan(i + 2), (Half)rng.NextDouble());
                }
                var input = Enumerable.Range(0, width).Select(_ => rng.NextSingle() - .5f).ToArray();
                var panel = new float[4 * width];
                var reference = new float[columns];
                var output = new float[columns];
                void Project(bool direct)
                {
                    if (direct)
                    {
                        if (!JevOsQuant.TrySingle(cpu, type, weights, input, output, columns, default)) throw new InvalidDataException();
                        return;
                    }
                    for (int c = 0; c < columns; c += 4)
                    {
                        JevOsQuant.Decode(cpu, type, weights.AsSpan(c * stride, stride * 4), panel, default);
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

    private static bool Equal(Span<float> a, Span<float> b) =>
        MemoryMarshal.AsBytes(a).SequenceEqual(MemoryMarshal.AsBytes(b));
}
