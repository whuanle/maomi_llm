using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

const int rows = 262;
using var scheduler = new CpuScheduler(1);
var kernel = new JevInt8Projection(scheduler);

Console.WriteLine("rows,width,columns,iteration,pack_ms,project_ms,packed_sha256,output_sha256");
foreach (var (width, columns) in new[] { (896, 4864), (4864, 896), (1024, 3072), (3072, 1024) })
{
    var random = new Random(1226 + width);
    var weights = Samples(random, width * columns);
    var input = Samples(random, width * rows);
    var output = new float[rows * columns];
    int groups = width / JevInt8Projection.Group;
    var packed = new byte[groups * columns * JevInt8Projection.Column];
    var scratch = new byte[groups * rows * JevInt8Projection.Activation];

    for (int i = 0; i <= 3; i++)
    {
        long start = Stopwatch.GetTimestamp();
        JevInt8Projection.Pack(weights, packed, width, default);
        long split = Stopwatch.GetTimestamp();
        kernel.Project(packed, input, output, scratch, rows, width, columns, fold: false, ct: default);
        long end = Stopwatch.GetTimestamp();
        if (i == 0) continue; // Warm up both kernels and touch all buffers.

        double packMs = Stopwatch.GetElapsedTime(start, split).TotalMilliseconds;
        double projectMs = Stopwatch.GetElapsedTime(split, end).TotalMilliseconds;
        string packedHash = Convert.ToHexString(SHA256.HashData(packed));
        string outputHash = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(output.AsSpan())));
        Console.WriteLine(FormattableString.Invariant(
            $"{rows},{width},{columns},{i},{packMs:F6},{projectMs:F6},{packedHash},{outputHash}"));
    }
}

static float[] Samples(Random random, int length)
{
    var data = new float[length];
    for (int i = 0; i < length; i++)
        data[i] = random.NextSingle() * 2f - 1f;
    return data;
}
