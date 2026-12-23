using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Translation;

static partial class Suite
{
    // Linked into the existing translation test host to reuse its access to
    // internal projection entry points. A single worker measures the kernel.
    internal static void MeasureProjections()
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        using var process = Process.GetCurrentProcess();
        if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
            process.ProcessorAffinity = nint.Parse(mask);
        using var scheduler = new CpuScheduler(1, 0);
        var cpu = CpuKernelDispatch.Prepare();
        var random = new Random(2814);
        Console.WriteLine("format,width,columns,rows,round,ms,bits");
        foreach (var (width, columns) in new[] { (1536, 6144), (2048, 6144), (6144, 2048) })
        foreach (uint type in new uint[] { 8, 12, 14, 0, 1 })
        {
            var runner = new QuantProjection(scheduler, 1, cpu, type);
            int rowBytes = type < 2 ? width * 2 : TranslationQuant.RowBytes(type, width);
            var weights = new byte[columns * rowBytes];
            random.NextBytes(weights);
            for (int i = 0; i < weights.Length; i += type switch { 8 => 34, 12 => 144, 14 => 210, _ => 2 })
            {
                if (type < 2) weights[i + 1] = (byte)((weights[i + 1] & 0x83) | 0x3b);
                else
                {
                    BinaryPrimitives.WriteHalfLittleEndian(weights.AsSpan(type == 14 ? i + 208 : i), (Half)0.0002f);
                    if (type == 12) BinaryPrimitives.WriteHalfLittleEndian(weights.AsSpan(i + 2), (Half)0.001f);
                }
            }
            string format = type switch { 8 => "Q8_0", 12 => "Q4_K", 14 => "Q6_K", 0 => "whole", _ => "segmented" };
            foreach (int rows in type < 2 ? new[] { 12, 33, 96 } : new[] { 1, 2, 3 })
            {
                float[] input = new float[rows * width], output = new float[rows * columns];
                for (int i = 0; i < input.Length; i++) input[i] = random.NextSingle() - .5f;
                for (int round = 0; round <= 5; round++)
                {
                    long start = Stopwatch.GetTimestamp();
                    if (type < 2)
                        Bf16Projection.ProjectColumns(weights, input, output, rows, columns, columns, type == 1, default);
                    else
                        runner.Run(weights, input, output, rows, default);
                    var ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    string bits = Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(
                        MemoryMarshal.AsBytes(output.AsSpan())));
                    if (round > 0) Console.WriteLine($"{format},{width},{columns},{rows},{round},{ms:F4},{bits}");
                }
            }
        }
    }
}
