using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Translation;

static partial class Suite
{
    internal static void CheckParallelProjection()
    {
        var cpu = CpuKernelDispatch.Prepare();
        CheckActivations(cpu);
        if (!cpu.UsesFma) { Console.WriteLine("SKIP parallel AVX2/FMA"); return; }
        using var scheduler = new CpuScheduler(4, 0);
        CheckAttention(cpu);
        CheckGatedProjection(scheduler, cpu);
        var projection = new Bf16ParallelProjection(scheduler, 4, segmented: false, minimumMacs: 2048 * 512);
        var segmented = new Bf16ParallelProjection(scheduler, 4, segmented: true, minimumMacs: 2048 * 512);
        var random = new Random(4238);
        foreach (bool split in new[] { false, true })
        foreach (var (width, rows, columns) in new[] { (2048, 1, 512), (2048, 1, 4098), (2048, 5, 2048),
            (2048, 28, 512), (6144, 4, 2048), (6144, 2, 1024), (2048, 3, 1025), (1536, 1, 2731), (1536, 5, 1026),
            (1536, 27, 109), (2048, 91, 67), (6144, 92, 69), (2048, 151, 71), (1536, 513, 65) })
        {
            var runner = split ? segmented : projection;
            var w = new byte[2 * width * columns];
            var x = new float[width * rows];
            var y = new float[columns * rows + 2];
            var reference = new float[columns * rows];
            random.NextBytes(w);
            for (int i = 1; i < w.Length; i += 2) w[i] = (byte)((w[i] & 0x83) | 0x3c);
            for (int i = 0; i < x.Length; i++) x[i] = random.NextSingle() - .5f;
            Array.Fill(y, float.NaN);
            Check.True(MappedLinear.TryBFloat16(cpu, w, x, reference, rows, split), "reference");
            Check.True(!runner.TryProject(w, x, y.AsSpan(1, reference.Length), rows, default), "missing caller permit");
            scheduler.Execute(ct =>
            {
                Check.Throws<OperationCanceledException>(() =>
                    runner.TryProject(w, x, y.AsSpan(1, reference.Length), rows, new(true)), "cancel");
                Check.True(y.All(float.IsNaN), "no writes on cancel or decline");
                Check.True(runner.TryProject(w, x, y.AsSpan(1, reference.Length), rows, ct), "parallel route");
            });
            Check.True(float.IsNaN(y[0]) && float.IsNaN(y[^1]), "guards");
            Check.True(MemoryMarshal.AsBytes(reference.AsSpan()).SequenceEqual(
                MemoryMarshal.AsBytes(y.AsSpan(1, reference.Length))), "parallel bit equality");
        }
        // Cancel a long matrix, then immediately reuse the destination. The
        // projection must join every helper before the pinned borrow expires.
        var weights = new byte[2 * 6144 * 2048];
        var values = new float[513 * 6144];
        var result = new float[513 * 2048];
        foreach (var runner in new[] { projection, segmented })
        {
            using var stop = new CancellationTokenSource();
            scheduler.Execute(_ =>
            {
                stop.CancelAfter(2);
                Check.Throws<OperationCanceledException>(() =>
                    runner.TryProject(weights, values, result, 513, stop.Token), "cancel long projection");
                Check.Equal(1, scheduler.ActiveCompute, "helpers joined on cancellation");
                Array.Fill(result, 19f);
                Check.True(runner.TryProject(weights, values.AsSpan(0, 6144),
                    result.AsSpan(0, 2048), 1, default), "retry after cancellation");
            });
            Check.True(result.AsSpan(0, 2048).IndexOfAnyExcept(0f) < 0 &&
                result.AsSpan(2048).IndexOfAnyExcept(19f) < 0, "no writes from expired borrow");
            Check.Equal(0, scheduler.ActiveCompute, "leaked workers");
        }
        CheckDelayedHelpers(scheduler);
        Console.WriteLine("PASS parallel rows, strides, odd vocabulary, cancellation, guards and exact outputs");
    }

    private static void CheckDelayedHelpers(CpuScheduler scheduler)
    {
        // Simulate a starved pool without changing the process thread limit.
        var pending = new Queue<IThreadPoolWorkItem>();
        bool reject = false, fault = false;
        var projection = new Bf16ParallelProjection(scheduler, 4, false, item =>
        {
            if (fault) throw new InvalidOperationException("simulated enqueue failure");
            if (reject) return false;
            pending.Enqueue(item);
            return true;
        });
        var weights = new byte[2 * 2048 * 2048];
        var input = new float[2048];
        var output = new float[2048];
        MemoryMarshal.Cast<byte, ushort>(weights.AsSpan()).Fill(0x3f80); // BF16 1
        void Project(int value)
        {
            Array.Fill(input, (float)value);
            Check.True(projection.TryProject(weights, input, output, 1, default), "caller completed");
            Check.True(output.AsSpan().IndexOfAnyExcept(2048f * value) < 0, "caller covered all columns");
        }

        scheduler.Execute(_ =>
        {
            Project(1);
            long start = GC.GetAllocatedBytesForCurrentThread();
            for (int i = 2; i < 10; i++) Project(i);
            Check.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - start, "hot caller allocates no jobs");
            Check.Equal(3, pending.Count, "delayed callbacks are bounded across projections");
        });
        Array.Fill(output, 19f);
        while (pending.TryDequeue(out var callback)) callback.Execute();
        Check.True(output.AsSpan().IndexOfAnyExcept(19f) < 0, "expired callback cannot write");

        scheduler.Execute(_ =>
        {
            reject = true;
            Project(11);
            reject = false;
            fault = true;
            Check.Throws<InvalidOperationException>(() => Project(12), "enqueue failure propagated");
            fault = false;
            Project(13);
            Check.Equal(3, pending.Count, "failed queue attempts release pending count");
        });
        while (pending.TryDequeue(out var callback)) callback.Execute();
        Check.Equal(0, scheduler.ActiveCompute, "no late CPU permits");
    }
}
