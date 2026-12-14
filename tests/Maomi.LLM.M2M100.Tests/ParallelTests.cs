using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models;

static partial class Suite
{
    internal static void CheckParallelProjection()
    {
        const int rows = 5, width = 1024, columns = 823;
        var random = new Random(876);
        var input = new float[rows * width];
        var weights = new float[columns * width];
        var expected = new float[rows * columns];
        var actual = new float[rows * columns + 2];
        foreach (float[] data in new[] { weights, input })
            for (int i = 0; i < data.Length; i++) data[i] = random.NextSingle() - 0.5f;
        using var scheduler = new CpuScheduler(2, 0);
        foreach (var cpu in new[] { CpuKernelDispatch.Prepare(), CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }) })
        {
            if (cpu.Mode != CpuKernelMode.Avx2) { Console.WriteLine("SKIP AVX2"); return; }
            var projection = new Float32ParallelProjection(scheduler, 2, cpu);
            bool Run(CancellationToken ct) => projection.TryProject(MemoryMarshal.AsBytes(weights.AsSpan()),
                input, actual.AsSpan(1, expected.Length), rows, ct);
            Check.Equal(true, MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(weights.AsSpan()), input, expected, rows), "reference");
            Array.Fill(actual, float.NaN);
            using var entered = new ManualResetEventSlim();
            using var release = new ManualResetEventSlim();
            var occupied = Task.Run(() => scheduler.Execute(_ => { entered.Set(); release.Wait(); }));
            try
            {
                Check.Equal(true, entered.Wait(TimeSpan.FromSeconds(10)), "competing request admitted");
                scheduler.Execute(ct => Check.Equal(false, Run(ct), "saturated scheduler declines without waiting"));
            }
            finally { release.Set(); occupied.GetAwaiter().GetResult(); }
            scheduler.Execute(ct =>
            {
                Check.Equal(true, actual.All(float.IsNaN), "declined projection made no writes");
                Check.Equal(true, Run(ct), "parallel projection");
            });
            Check.Equal(true, float.IsNaN(actual[0]) && float.IsNaN(actual[^1]), "guard columns");
            Check.Equal(true, MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(
                MemoryMarshal.AsBytes(actual.AsSpan(1, expected.Length))), "strided results including tail");
            Check.Equal(0, scheduler.ActiveCompute, "all workers returned");
        }
        Console.WriteLine("PASS FP32 odd column count, FMA policy, saturated scheduler and guard columns");
    }
}
