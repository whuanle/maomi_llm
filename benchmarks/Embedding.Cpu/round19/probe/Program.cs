using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
using var scheduler = new CpuScheduler(1);
var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
if (!JevInt8Projection.Supported(cpu)) throw new PlatformNotSupportedException();
var int8 = new JevInt8Projection(scheduler);
var fp32 = new JevEmbedProjection(scheduler, cpu);

Console.WriteLine("type,rows,width,columns,iteration,ms,sha256");
foreach (int rows in args.Select(int.Parse))
foreach (var (width, columns) in new[] { (896, 4864), (4864, 896), (1024, 3072), (3072, 1024), (896, 896), (1024, 2048) })
{
    bool packed = Math.Max(width, columns) >= 3072;
    var rng = new Random(1226 + width + rows);
    float[] Samples(int count)
    {
        float[] values = new float[count];
        for (int i = 0; i < count; i++) values[i] = rng.NextSingle() * 2f - 1f;
        return values;
    }
    float[] w = Samples(width * columns), x = Samples(rows * width);
    float[] y = new float[rows * columns];
    byte[] panels = new byte[columns * (width / 128) * JevInt8Projection.Column];
    byte[] temp = new byte[rows * (width / 128) * JevInt8Projection.Activation];
    if (packed) JevInt8Projection.Pack(w, panels, width, default);
    for (int i = 0; i <= 3; i++)
    {
        long start = Stopwatch.GetTimestamp();
        if (packed) int8.Project(panels, x, y, temp, rows, width, columns, false, default);
        else fp32.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, y, rows, width, columns, false, default);
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (i == 0) continue;
        string digest = Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(y.AsSpan())));
        Console.WriteLine($"{(packed ? "int8" : "fp32")},{rows},{width},{columns},{i},{ms:F6},{digest}");
    }
}
