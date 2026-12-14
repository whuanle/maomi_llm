// Compiled together with the model-private kernels by bf16-stream.ps1.
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Translation;

if (args.Length != 3 && args is not [_, _, _, "groups" or "decode"])
    throw new ArgumentException("Expected worker-count affinity-mask samples [groups|decode].");
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
int workers = int.Parse(args[0]), samples = int.Parse(args[2]);
using var process = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) process.ProcessorAffinity = nint.Parse(args[1]);
var cpu = CpuKernelDispatch.Prepare();
if (cpu.Mode != CpuKernelMode.Avx2 || !cpu.UsesFma) throw new PlatformNotSupportedException("AVX2/FMA required.");
var rng = new Random(841);
var weights = new byte[256 << 20];
rng.NextBytes(weights);
for (int i = 1; i < weights.Length; i += 2) weights[i] = (byte)((weights[i] & 0x83) | 0x3c);
Console.WriteLine("case,workers,width,columns,rows,sample,version,peak,ms,logical_GB_s,GFLOP_s");
bool decode = args is [_, _, _, "decode"];
if (args is [_, _, _, "groups"])
{
    foreach (int rows in new[] { 2, 3 })
    {
        CompareGroups("hy-vocab", 2048, 65536, rows, false);
        CompareGroups("index-vocab", 2048, 65536, rows, true);
        CompareGroups("plamo-vocab", 1536, 87376, rows, true);
    }
    return;
}

// A streaming reference using the same 256 MiB array and process affinity.
if (!decode)
using (var scheduler = new CpuScheduler(workers))
{
    var parts = new Vector256<byte>[workers];
    var expected = Read(weights);
    for (int i = -3; i < samples; i++)
    {
        long start = Stopwatch.GetTimestamp();
        scheduler.ParallelFor(workers, workers, (lo, hi, _) =>
        {
            int chunk = weights.Length / 32;
            int first = chunk * lo / workers * 32;
            parts[lo] = Read(weights.AsSpan(first, chunk * hi / workers * 32 - first));
        });
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        Vector256<byte> sum = default;
        foreach (var part in parts) sum ^= part;
        if (sum != expected) throw new InvalidDataException("Read checksum.");
        if (i >= 0) Record("read", 2048, 65536, 0, i, "read", scheduler, ms);
    }
}

var shapes = new[]
{
    ("hy-kv", 2048, 512, 1, false),
    ("index-kv", 2048, 512, 1, true),
    ("hy-q", 2048, 2048, 1, false),
    ("hy-up", 2048, 6144, 1, false),
    ("hy-down", 6144, 2048, 1, false),
    ("hy-vocab", 2048, 65536, 1, false),
    ("index-vocab", 2048, 65536, 1, true),
    ("plamo-vocab", 1536, 87376, 1, true),
    ("hy-prefill", 2048, 6144, 30, false),
    ("index-prefill", 2048, 6144, 37, true),
    ("plamo-prefill", 1536, 6144, 27, true)
};
if (decode)
{
    // Rotate through 256 MiB for every shape. Both kernels have the same
    // admission thresholds, including the small K/V projections.
    shapes = (from n in new[] { 1, 2, 3 }
              from shape in new[]
              {
                  ("hy-kv", 2048, 512, false), ("hy-vocab", 2048, 65536, false),
                  ("hy-down", 6144, 2048, false), ("index-vocab", 2048, 65536, true),
                  ("index-down", 6144, 2048, true), ("plamo-vocab", 1536, 87376, true)
              }
              select (shape.Item1, shape.Item2, shape.Item3, n, shape.Item4)).ToArray();
}
foreach (var (name, width, columns, rows, split) in shapes)
{
    // Traverse the full bank for each decoding pair, avoiding a hot 2 MiB matrix.
    int size = checked(width * columns * 2);
    int repeat = rows > 1 && !decode ? 1 : weights.Length / size;
    var input = new float[rows * width];
    for (int i = 0; i < input.Length; i++) input[i] = rng.NextSingle() - .5f;
    var a = new float[rows * columns * repeat];
    var b = new float[a.Length];
    using var baseline = new CpuScheduler(workers);
    using var candidate = new CpuScheduler(workers);
    int oldMacs = width == 1536 ? 1536 * 2048 : decode ? 1 << 20 : 4 << 20;
    int newMacs = width == 1536 ? oldMacs : 1 << 20;
    var oldPath = new PreviousParallel(baseline, workers, split, minimumMacs: oldMacs);
    var newPath = new Bf16ParallelProjection(candidate, workers, split, minimumMacs: newMacs);
    for (int i = -3; i < samples; i++)
    {
        for (int j = 0; j < 2; j++)
        {
            bool old = ((i + j) & 1) == 0;
            var scheduler = old ? baseline : candidate;
            long start = Stopwatch.GetTimestamp();
            scheduler.Execute(ct =>
            {
                for (int r = 0; r < repeat; r++)
                {
                    var w = weights.AsSpan(r * size, size);
                    var y = (old ? a : b).AsSpan(r * columns * rows, columns * rows);
                    bool used = old
                        ? oldPath.TryProject(w, input, y, rows, ct) || BaseProjection.TryProject(cpu, w, input, y, rows, split, ct)
                        : newPath.TryProject(w, input, y, rows, ct) || Bf16Projection.TryProject(cpu, w, input, y, rows, split, ct);
                    if (!used) throw new InvalidOperationException("Unexpected fallback.");
                }
            });
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds / repeat;
            if (i >= 0) Record(name, width, columns, rows, i, old ? "old" : "new", scheduler, ms);
        }
        if (!MemoryMarshal.AsBytes(a.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(b.AsSpan())))
            throw new InvalidDataException($"Output mismatch in {name}, pair {i}.");
    }
}

// Same current kernel, same weight bank, one call per row versus a single multi-row call.
void CompareGroups(string name, int width, int columns, int rows, bool split)
{
    var input = new float[rows * width];
    for (int i = 0; i < input.Length; i++) input[i] = rng.NextSingle() - .5f;
    var separate = new float[rows * columns];
    var grouped = new float[separate.Length];
    using var scheduler = new CpuScheduler(workers);
    var projection = new Bf16ParallelProjection(scheduler, workers, split);
    for (int i = -3; i < samples; i++)
    {
        for (int j = 0; j < 2; j++)
        {
            int count = ((i + j) & 1) == 0 ? 1 : rows;
            var output = count == 1 ? separate : grouped;
            long start = Stopwatch.GetTimestamp();
            scheduler.Execute(ct =>
            {
                var w = weights.AsSpan(0, width * columns * 2);
                for (int r = 0; r < rows; r += count)
                {
                    var x = input.AsSpan(r * width, count * width);
                    var y = output.AsSpan(r * columns, count * columns);
                    if (!projection.TryProject(w, x, y, count, ct) && !Bf16Projection.TryProject(cpu, w, x, y, count, split, ct))
                        throw new InvalidOperationException("Unexpected fallback.");
                }
            });
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            if (i >= 0) Record(name, width, columns, rows, i, count == 1 ? "separate" : "grouped", scheduler, ms);
        }
        if (!MemoryMarshal.AsBytes(separate.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(grouped.AsSpan())))
            throw new InvalidDataException($"Group output mismatch in {name}, pair {i}.");
    }
}

void Record(string name, int width, int columns, int rows, int sample, string version, CpuScheduler scheduler, double ms)
{
    if (scheduler.ActiveCompute != 0 || scheduler.QueuedOperations != 0 || scheduler.HighWaterCompute > workers)
        throw new InvalidDataException("CPU permits.");
    double rate = 2.0 * width * columns / ms / 1e6;
    double reads = version == "separate" ? rate * rows : rate;
    Console.WriteLine($"{name},{workers},{width},{columns},{rows},{sample + 1},{version},{scheduler.HighWaterCompute},{ms:F7},{reads:F3},{rate*rows:F3}");
}

static Vector256<byte> Read(ReadOnlySpan<byte> bytes)
{
    var v = MemoryMarshal.Cast<byte, Vector256<byte>>(bytes);
    Vector256<byte> a = default, b = default, c = default, d = default;
    int i = 0;
    for (; i <= v.Length - 4; i += 4)
    {
        a ^= v[i];
        b ^= v[i + 1];
        c ^= v[i + 2];
        d ^= v[i + 3];
    }
    for (; i < v.Length; i++) a ^= v[i];
    return a ^ b ^ c ^ d;
}
