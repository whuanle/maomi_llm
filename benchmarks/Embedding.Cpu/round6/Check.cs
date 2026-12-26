using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;
using System.Runtime.InteropServices;

namespace Maomi.LLM.JevEmbed.Tests;

internal static class Check
{
    internal static int Main(string[] args)
    {
        if (args.Length != 0) return Program.Main(args);
        using var scheduler = new CpuScheduler(4, 0);
        var current = new JevEmbedProjection(scheduler, CpuKernelDispatch.Prepare(
            new() { AllowFp32Accumulation = true, Fma = FmaMode.Required }));
        var reference = new JevEmbedProjection(scheduler, CpuKernelDispatch.Prepare(
            new() { AllowFp32Accumulation = false, Fma = FmaMode.Required }));
        var random = new Random(1226);
        float[] Data(int n)
        {
            var x = new float[n];
            for (int i = 0; i < n; i++) x[i] = random.NextSingle() - .5f;
            return x;
        }

        int checks = 0;
        foreach (int width in new[] { 896, 1024, 2048 })
        {
            const int cols = 80;
            var weights = Data(width * cols);
            foreach (int rows in new[] { 63, 64, 65, 143, 144, 145, 146, 191, 192, 193, 287, 288, 289, 1023, 1024 })
            {
                var input = Data(width * rows);
                var expected = new float[rows * cols];
                var result = new float[expected.Length];
                reference.Project(MemoryMarshal.AsBytes(weights.AsSpan()), input, expected, rows,
                    width, cols, false, default);
                Program.Throws<OperationCanceledException>(() => current.Project(
                    MemoryMarshal.AsBytes(weights.AsSpan()), input, result, rows, width, cols, false, new(true)));
                foreach (bool parallel in new[] { false, true })
                {
                    Array.Fill(result, float.NaN);
                    void Run(CancellationToken ct) => current.Project(MemoryMarshal.AsBytes(weights.AsSpan()),
                        input, result, rows, width, cols, false, ct);
                    if (parallel) scheduler.Execute(Run);
                    else Run(default);
                    Program.Require(MemoryMarshal.AsBytes(result.AsSpan()).SequenceEqual(
                        MemoryMarshal.AsBytes(expected.AsSpan())), $"Different output at {rows}x{width}.");
                    Program.Require(scheduler.ActiveCompute == 0, "Projection did not join.");
                    checks++;
                }
            }
        }

        // Observe the first store before signalling. The cancellation must interrupt
        // an active projection while borrowed buffers and permits remain live.
        const int n = 1024;
        var w = Data(n * n);
        var x = Data(n * n);
        var y = new float[n * n];
        Array.Fill(y, float.NaN);
        using var cts = new CancellationTokenSource();
        using var done = new ManualResetEventSlim();
        var observer = new Thread(() =>
        {
            while (!done.IsSet && float.IsNaN(Volatile.Read(ref y[0]))) Thread.Yield();
            if (!done.IsSet) cts.Cancel();
        });
        observer.Start();
        void Project(CancellationToken ct) =>
            current.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, y, n, n, n, false, ct);
        try
        {
            Program.Throws<OperationCanceledException>(() => scheduler.Execute(Project, cts.Token));
        }
        finally
        {
            done.Set();
            observer.Join();
        }
        Program.Require(float.IsFinite(y[0]) && y.Any(float.IsNaN) && scheduler.ActiveCompute == 0,
            "Expected partial output and no active workers.");
        scheduler.Execute(Project);
        var baseline = new float[y.Length];
        reference.Project(MemoryMarshal.AsBytes(w.AsSpan()), x, baseline, n, n, n, false, default);
        Program.Require(MemoryMarshal.AsBytes(y.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(baseline.AsSpan()))
            && scheduler.ActiveCompute == 0, "Recovery failed.");
        Console.WriteLine($"PASS {checks} byte comparisons, {checks/2} pre-cancels, active cancel and recovery.");
        return 0;
    }
}
