using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

// Diagnostic ceilings only. No sample or network time is derived from this loop.
if (!Fma.IsSupported || !Avx2.IsSupported) throw new PlatformNotSupportedException();
var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
Console.WriteLine("round,case,unit,seconds,value,checksum");
var random = new Random(23);
float[] Data(int length) => Enumerable.Range(0, length).Select(_ => random.NextSingle() - .5f).ToArray();
var weights = PackedConvolution.Pack(Data(480 * 480), 480, 480, 1, false);
var input = Data(480 * 480);
var output = new float[input.Length];
var bias = Data(480);
for (int r = 0; r < 3; r++)
{
    Measure(r, "register", "GFLOP/s", 192d * 40_000_000, () => Accumulate(40_000_000, .999999f, .75f));
    Measure(r, "packed480", "GFLOP/s", 2d * 480 * 480 * 480 * 160, () =>
    {
        for (int i = 0; i < 160; i++) weights.Run(cpu, input, bias, output, 1, 480, 1, 1);
        return output[31];
    });
    foreach (int kib in new[] { 16, 512, 8192, 65536 })
    {
        byte[] src = new byte[kib * 1024], dst = new byte[src.Length];
        random.NextBytes(src);
        int count = (1 << 30) / src.Length;
        Measure(r, $"copy{kib}KiB", "GB/s", (double)src.Length * count, () =>
        {
            for (int i = 0; i < count; i++) src.AsSpan().CopyTo(dst);
            return dst[37];
        });
    }
}

static void Measure(int r, string name, string unit, double work, Func<float> action)
{
    action();
    long start = Stopwatch.GetTimestamp();
    float value = action();
    double seconds = Stopwatch.GetElapsedTime(start).TotalSeconds;
    Console.WriteLine(FormattableString.Invariant($"{r},{name},{unit},{seconds},{work / seconds / 1e9},{value}"));
}

[MethodImpl(MethodImplOptions.NoInlining)]
static float Accumulate(int iterations, float scale, float offset)
{
    var m = Vector256.Create(scale);
    var b = Vector256.Create(offset);
    var x0 = Vector256.Create(1f);
    var x1 = Vector256.Create(2f);
    var x2 = Vector256.Create(3f);
    var x3 = Vector256.Create(4f);
    var x4 = Vector256.Create(5f);
    var x5 = Vector256.Create(6f);
    var x6 = Vector256.Create(7f);
    var x7 = Vector256.Create(8f);
    var x8 = Vector256.Create(9f);
    var x9 = Vector256.Create(10f);
    var x10 = Vector256.Create(11f);
    var x11 = Vector256.Create(12f);
    for (int j = 0; j < iterations; j++)
    {
        x0 = Fma.MultiplyAdd(x0, m, b);
        x1 = Fma.MultiplyAdd(x1, m, b);
        x2 = Fma.MultiplyAdd(x2, m, b);
        x3 = Fma.MultiplyAdd(x3, m, b);
        x4 = Fma.MultiplyAdd(x4, m, b);
        x5 = Fma.MultiplyAdd(x5, m, b);
        x6 = Fma.MultiplyAdd(x6, m, b);
        x7 = Fma.MultiplyAdd(x7, m, b);
        x8 = Fma.MultiplyAdd(x8, m, b);
        x9 = Fma.MultiplyAdd(x9, m, b);
        x10 = Fma.MultiplyAdd(x10, m, b);
        x11 = Fma.MultiplyAdd(x11, m, b);
    }
    return Vector256.Sum(x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8 + x9 + x10 + x11);
}
