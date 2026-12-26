using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

var cpu = CpuKernelDispatch.Prepare(new()
{
    Mode = CpuKernelMode.Avx2,
    Fma = FmaMode.Required,
    AllowFp32Accumulation = true
});
using var scheduler = new CpuScheduler(1, 0);
var projection = new JevEmbedProjection(scheduler, cpu);
Console.WriteLine("width,columns,fold,rows,iterations,ms_per_call,sha256,rounds");
foreach (int rows in new[] { 12, 256 })
{
    Measure(896, 4864, false, rows);
    Measure(896, 4864, true, rows);
    Measure(1024, 2048, false, rows);
    Measure(1024, 3072, true, rows);
}

void Measure(int width, int columns, bool fold, int rows)
{
    var random = new Random(173 + width + columns + rows);
    float[] Data(int length)
    {
        var values = new float[length];
        for (int i = 0; i < length; i++) values[i] = random.NextSingle() - .5f;
        return values;
    }

    var weights = Data(width * columns);
    var input = Data(rows * width);
    var output = new float[rows * columns];
    var gate = fold ? Data(output.Length) : null;
    Array.Fill(output, float.NaN);

    long Call()
    {
        // Folding consumes the gate in place. Restore it outside every timed interval.
        gate?.CopyTo(output, 0);
        var bytes = MemoryMarshal.AsBytes(weights.AsSpan());
        long start = Stopwatch.GetTimestamp();
        projection.Project(bytes, input, output, rows, width, columns, fold, default);
        return Stopwatch.GetTimestamp() - start;
    }

    Call();
    if (!Array.TrueForAll(output, float.IsFinite))
        throw new InvalidOperationException($"Non-finite output at {rows}x{width}x{columns}, fold={fold}.");
    var hash = SHA256.HashData(MemoryMarshal.AsBytes(output.AsSpan()));
    long warmupTicks = Call();
    const int rounds = 5;
    int iterations = Math.Clamp((int)Math.Round(.075 * Stopwatch.Frequency / Math.Max(1, warmupTicks)), 1, 512);
    var times = new double[rounds];
    for (int round = 0; round < rounds; round++)
    {
        long ticks = 0;
        for (int i = 0; i < iterations; i++) ticks += Call();
        times[round] = ticks * 1000.0 / Stopwatch.Frequency / iterations;
    }
    if (!hash.AsSpan().SequenceEqual(SHA256.HashData(MemoryMarshal.AsBytes(output.AsSpan()))))
        throw new InvalidOperationException($"Unstable output at {rows}x{width}x{columns}, fold={fold}.");
    Array.Sort(times);
    Console.WriteLine(FormattableString.Invariant(
        $"{width},{columns},{(fold ? 1 : 0)},{rows},{iterations},{times[rounds / 2]:F6},{Convert.ToHexStringLower(hash)},{rounds}"));
}
