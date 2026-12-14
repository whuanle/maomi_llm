// Compile alongside the current Bf16Projection and a renamed copy of the baseline.
// See docs/benchmarks/native-bandwidth-2026-12-13.md for the build command.
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Translation;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
bool parallel = args is [_, "--parallel-tiles"];
bool tiles = parallel || args is [_, "--tiles"];
if (args.Length > 1 && !tiles) throw new ArgumentException("Expected [mask [--tiles|--parallel-tiles]].");
if (args.Length > 0 && (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()))
{
    using var process = Process.GetCurrentProcess();
    process.ProcessorAffinity = nint.Parse(args[0]);
}

var cpu = CpuKernelDispatch.Prepare();
var random = new Random(3);
using var scheduler = parallel ? new CpuScheduler(4) : null;
int[] sizes = tiles ? [1, 18, 24, 26, 27, 28, 29, 37, 64, 82, 90, 91, 103, 129, 256, 513] : [30, 37, 96, 4, 5, 1, 2];
if (parallel) sizes = [27, 37, 82, 103];
bool[] modes = tiles ? [true] : [false, true];
Console.WriteLine("width,rows,cols,segmented,sample,a_ms,b_ms");
foreach (int width in new[] { 2048, 6144, 1536 })
foreach (int rows in sizes)
foreach (bool segmented in modes)
{
    int columns = rows == 1 ? 65536 : (tiles && !parallel ? 3145728 : 12582912) / width;
    var input = new float[rows * width];
    var weights = new byte[2 * width * columns];
    var reference = new float[rows * columns];
    var candidate = new float[rows * columns];
    random.NextBytes(weights);
    for (int i = 1; i < weights.Length; i += 2) weights[i] = (byte)((weights[i] & 0x83) | 0x3c);
    for (int i = 0; i < input.Length; i++) input[i] = random.NextSingle();
    var ms = new double[2];
    for (int sample = -2; sample <= (parallel ? 20 : 9); sample++)
    {
        for (int pass = 0; pass < 2; pass++)
        {
            int version = (pass + sample) & 1;
            long start = Stopwatch.GetTimestamp();
            if (scheduler is not null)
            {
                // Match the compact column shards of Hunyuan's --kernels run.
                scheduler.ParallelFor(columns / 4, 4, (lo, hi, ct) =>
                {
                    int first = lo * 4, count = (hi - lo) * 4;
                    var w = weights.AsSpan(first * width * 2, count * width * 2);
                    var y = (version == 0 ? reference : candidate).AsSpan(first * rows, count * rows);
                    bool used = version == 0
                        ? BaseProjection.TryProject(cpu, w, input, y, rows, segmented, ct)
                        : Bf16Projection.TryProject(cpu, w, input, y, rows, segmented, ct);
                    if (!used) throw new InvalidOperationException("Unsupported shard.");
                });
            }
            else if (version == 0)
            {
                // Two rows used the model's existing MappedLinear fallback at the checkpoint.
                if (!BaseProjection.TryProject(cpu, weights, input, reference, rows, segmented, default) &&
                    !(rows == 2 && MappedLinear.TryBFloat16(cpu, weights, input, reference, rows, segmented)))
                    throw new InvalidOperationException("Unsupported baseline.");
            }
            else if (!Bf16Projection.TryProject(cpu, weights, input, candidate, rows, segmented, default))
                throw new InvalidOperationException("Unsupported candidate.");
            ms[version] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        }
        if (!MemoryMarshal.AsBytes(reference.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(candidate.AsSpan())))
            throw new InvalidDataException($"Mismatch for width={width}, rows={rows}, segmented={segmented}.");
        if (sample > 0)
            Console.WriteLine($"{width},{rows},{columns},{segmented},{sample},{ms[0]:F5},{ms[1]:F5}");
    }
}
