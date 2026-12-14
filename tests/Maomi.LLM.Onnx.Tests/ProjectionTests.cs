using System.Diagnostics;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Onnx;

internal static class ProjectionTests
{
    internal static void Run(string directory, bool blocks = false, bool stream = false)
    {
        if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("ONNX_BENCH_AFFINITY") is string mask)
            Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
        var loader = new ModelLoader(new() { CpuKernels = new() { AllowFp32Accumulation = true } });
        using var scheduler = loader.CpuScheduler;
        Console.WriteLine("rows,k,n,packed,repetitions,median_us,workspace,allocated");
        (int, int)[] shapes = stream
            ? [(255, 256), (256, 240), (256, 256), (257, 272), (383, 512), (1536, 384), (8192, 256)]
            : blocks
            ? [(255, 256), (256, 240), (256, 256), (257, 272), (383, 512), (8192, 256)]
            : [(257, 48), (8192, 16), (384, 384), (384, 1536), (1536, 384)];
        foreach (var (k, n) in shapes)
        {
            // All partial sums are exact in FP32. Use independent integer arithmetic
            // for the seven table entries, including the final column of every panel.
            var expected = new int[7 * n];
            for (int id = 0; id < 7; id++)
            for (int c = 0; c < n; c++)
            {
                int sum = c % 29 - 14;
                for (int j = 0; j < k; j++) sum += ((id * k + j) % 13 - 6) * ((j * n + c) % 17 - 8);
                expected[id * n + c] = sum;
            }

            using var model = loader.LoadOnnxTokens(Path.Combine(directory, $"projection-{k}-{n}.onnx"));
            int[] sizes = stream ? (k == 8192 ? [128] : [127, 128, 129, 159, 160, 161, 257]) :
                blocks ? [1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 17, 24, 47, 48, 49] :
                k is 257 or 8192 ? [1, 2, 3, 4, 5, 6, 7, 11, 13] : [6, 24, 64, 256, 512, 528];
            foreach (int rows in sizes)
            foreach (bool packed in new[] { false, true })
            {
                using var session = packed ? model.CreatePackedSession(1, rows) : model.CreateSession(1, rows);
                if (session.UsesPackedWeights != (packed && loader.Kernels.UsesFp32Fma))
                    throw new InvalidOperationException("Unexpected packing path.");
                var ids = Enumerable.Range(0, rows).Select(i => (long)((i * 3 + 5) % 7)).ToArray();
                OnnxTokenInput[] feeds = [new("ids", ids)];
                var output = new float[rows * n];
                // Finish collections from the previous large arena before warming
                // this shape. No collection or setup belongs to the timed samples.
                GC.Collect(2, GCCollectionMode.Forced, blocking: true);
                GC.WaitForPendingFinalizers();
                long warmStart = Stopwatch.GetTimestamp();
                session.Run(feeds, output);
                _ = Stopwatch.GetElapsedTime(warmStart).TotalMicroseconds;
                int repeats = Math.Max(1, 16_000_000 / (rows * k * n));
                var times = new double[5];
                long start = GC.GetAllocatedBytesForCurrentThread();
                for (int sample = 0; sample < times.Length; sample++)
                {
                    long tick = Stopwatch.GetTimestamp();
                    for (int i = 0; i < repeats; i++) session.Run(feeds, output);
                    times[sample] = Stopwatch.GetElapsedTime(tick).TotalMicroseconds / repeats;
                }
                long allocated = GC.GetAllocatedBytesForCurrentThread() - start;
                if (allocated != 0) throw new InvalidOperationException($"Projection allocated {allocated} bytes.");
                Verify();
                if (stream)
                {
                    // Reuse the same arena with different activations. Scratch may
                    // overlap rows that are computed at the end of each forward pass.
                    for (int i = 0; i < ids.Length; i++) ids[i] = (ids[i] + 1) % 7;
                    session.Run(feeds, output);
                    Verify();
                }
                void Verify()
                {
                    for (int i = 0; i < rows; i++)
                    for (int c = 0; c < n; c++)
                        if (output[i * n + c] != expected[(int)ids[i] * n + c])
                            throw new InvalidDataException($"Projection mismatch at {i},{c} for {rows}x{k}x{n}.");
                }
                Array.Sort(times);
                Console.WriteLine(FormattableString.Invariant($"{rows},{k},{n},{session.UsesPackedWeights},{repeats},{times[2]:F4},{session.WorkspaceBytes},{allocated}"));
            }
        }
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
            throw new InvalidOperationException("Projection benchmark leaked resources.");
    }
}
