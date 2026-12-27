#if WITH_PREVIOUS
using Reference = Previous.PackedProjection;
#else
using Reference = Maomi.LLM.Runtime.Models.Embedding.PackedProjection;
#endif
using System.Diagnostics;
using System.Globalization;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (!PackedProjection.Supported(CpuKernelDispatch.Prepare()))
    throw new PlatformNotSupportedException("The probe requires AVX2 and FMA.");

using var scheduler = new CpuScheduler(maxConcurrency: 2);
var packer = new BertPanelPacker(scheduler, 2);
var random = new Random(1227);
Console.WriteLine("kernel,width,columns,rows,old_us,new_us,speedup");
foreach (var (width, columns) in new[] { (384, 384), (384, 1536), (1536, 384), (512, 512), (2048, 512) })
{
    var source = Values(width * columns);
    var packed = new float[source.Length];
    var previous = new float[source.Length];
    scheduler.Execute(ct =>
    {
        try
        {
            BertPanelPacker.Pack(packer, source, packed, width, new CancellationToken(true));
            throw new InvalidOperationException("Expected cancellation.");
        }
        catch (OperationCanceledException) { }
        Compare("pack", width, columns, 0,
            () => Reference.Pack(source, previous, width, ct),
            () => BertPanelPacker.Pack(packer, source, packed, width, ct),
            previous, packed);
    });
    if (scheduler.ActiveCompute != 0) throw new InvalidOperationException("Permit leak.");

#if WITH_PREVIOUS
    foreach (int rows in new[] { 7, 8, 9, 10, 11, 12, 13, 16, 17, 32 })
    {
        var input = Values(width * rows);
        var oldResult = new float[rows * columns];
        var newResult = new float[rows * columns];
        Compare("project", width, columns, rows,
            () => Reference.Project(previous, input, oldResult, rows, width, columns, default),
            () => PackedProjection.Project(packed, input, newResult, rows, width, columns, default),
            oldResult, newResult);
    }
#endif
}

float[] Values(int count)
{
    var result = new float[count];
    for (int i = 0; i < count; i++) result[i] = random.NextSingle() - .5f;
    return result;
}

static void Compare(string kernel, int width, int columns, int rows, Action first, Action second,
    float[] expected, float[] actual)
{
    first();
    second();
    if (!expected.AsSpan().SequenceEqual(actual)) throw new InvalidDataException(kernel);
    double[] baseline = new double[8], candidate = new double[8];
    int count = Math.Max(3, 4_000_000 / (width * columns));
    for (int turn = 0; turn < baseline.Length; turn++)
    {
        if (turn % 2 == 0) baseline[turn] = Time(first, count);
        candidate[turn] = Time(second, count);
        if (turn % 2 != 0) baseline[turn] = Time(first, count);
    }
    Array.Sort(baseline);
    Array.Sort(candidate);
    double oldUs = (baseline[3] + baseline[4]) / 2;
    double newUs = (candidate[3] + candidate[4]) / 2;
    Console.WriteLine($"{kernel},{width},{columns},{rows},{oldUs:F3},{newUs:F3},{oldUs / newUs:F4}");
}

static double Time(Action body, int count)
{
    long start = Stopwatch.GetTimestamp();
    for (int i = 0; i < count; i++) body();
    return Stopwatch.GetElapsedTime(start).TotalMicroseconds / count;
}
