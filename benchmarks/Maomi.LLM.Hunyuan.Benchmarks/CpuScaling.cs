using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Models.Translation;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;

internal static class CpuScaling
{
    internal static async Task Run(string[] args, string sha)
    {
        bool kernels = args[0] == "--kernels";
        if ((kernels ? args.Length != 4 : args.Length is < 5 or > 8) ||
            !int.TryParse(args[1], out int workers) || workers is < 1 or > 64 ||
            !int.TryParse(args[2], out int samples) || samples is < 1 or > 1000)
            throw new ArgumentException("Expected --kernels workers samples mask or --scaling workers samples mask exportDirectory [sessions [projectionThreads [retainedKvBlocks]]].");
        long mask = CpuAffinity.Resolve(args[3]);
        int concurrency = workers;
        if (args.Length >= 6 && (!int.TryParse(args[5], out concurrency) || concurrency < 1 || concurrency > workers))
            throw new ArgumentException("Sessions must be between 1 and workers.");
        int projections = args.Length >= 7 ? int.Parse(args[6]) : 4;
        int retained = args.Length == 8 ? int.Parse(args[7]) : 0;
        ArgumentOutOfRangeException.ThrowIfNegative(retained);
        if (projections < 1) throw new ArgumentOutOfRangeException(nameof(args));
        if (mask != 0)
        {
            if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux())
            {
                using var process = Process.GetCurrentProcess();
                process.ProcessorAffinity = checked((nint)mask);
                if (process.ProcessorAffinity != mask) throw new InvalidOperationException("CPU mask unavailable.");
            }
            else throw new PlatformNotSupportedException("Use mask 0 to inherit affinity.");
        }

        if (kernels) Kernels(workers, samples, mask);
        else await Translate(args[4], sha, workers, samples, mask, concurrency, projections, retained);
    }

    private static void Kernels(int workers, int samples, long mask)
    {
        var cpu = CpuKernelDispatch.Prepare();
        if (!cpu.UsesFma || cpu.Mode != CpuKernelMode.Avx2)
            throw new PlatformNotSupportedException("This experiment requires AVX2 and FMA.");
        using var scheduler = new CpuScheduler(workers);
        int nested = 0;
        scheduler.Execute(ct => scheduler.ParallelFor(workers, workers, (lo, hi, _) =>
        {
            if (lo != 0 || hi != workers) throw new InvalidOperationException("Unexpected nested partition.");
            Interlocked.Increment(ref nested);
        }, ct));
        if (nested != 1) throw new InvalidOperationException("Nested execution changed.");

        var rng = new Random(841);
        const int width = 2048, columns = 65536;
        var weights = new byte[columns * width * 2];
        rng.NextBytes(weights);
        // Bound BF16 exponents so the dot products remain finite.
        for (int i = 1; i < weights.Length; i += 2)
            weights[i] = (byte)((weights[i] & 0x83) | 0x3c);
        Console.WriteLine("case,workers,mask,m,n,k,sample,ms,weight_GB_s,GFLOP_s,run_peak_workers");
        var sums = new Vector256<byte>[workers];
        var expected = Read(weights);
        Measure("read", 0, columns, (lo, hi, _) =>
        {
            int first = weights.Length / 32 * lo / workers * 32;
            int end = weights.Length / 32 * hi / workers * 32;
            sums[lo] = Read(weights.AsSpan(first, end - first));
        }, () =>
        {
            Vector256<byte> sum = default;
            foreach (var part in sums) sum ^= part;
            if (sum != expected) throw new InvalidDataException("Read checksum mismatch.");
        }, stream: true);

        Project("decode", 1, columns, false);
        Project("prefill", 30, 6144, false);
        Project("segmented", 37, 6144, true);
        Project("long", 96, 6144, false);
        Project("pair", 2, 6144, false);
        Project("tail1", 4, 6144, false);
        Project("tail2", 5, 6144, false);
        CheckDrained(scheduler);

        void Project(string name, int rows, int n, bool segmented)
        {
            var input = new float[rows * width];
            for (int i = 0; i < input.Length; i++) input[i] = rng.NextSingle() - .5f;
            var reference = new float[rows * n];
            var result = new float[reference.Length];
            if (!MappedLinear.TryBFloat16(cpu, weights.AsSpan(0, n * width * 2), input, reference, rows, segmented))
                throw new InvalidOperationException("No reference kernel.");
            // Each shard stores a compact M x shardWidth matrix. Compare it row-wise outside the timer.
            if (name == "pair") Run(true);
            Run(false);

            void Run(bool independent) => Measure(independent ? "independent" : name, rows, n, (lo, hi, ct) =>
            {
                int first = lo * 4, count = (hi - lo) * 4;
                var w = weights.AsSpan(first * width * 2, count * width * 2);
                var y = result.AsSpan(first * rows, count * rows);
                if (independent)
                {
                    for (int row = 0; row < rows; row++)
                        if (!Bf16Projection.TryProject(cpu, w, input.AsSpan(row * width, width),
                            y.Slice(row * count, count), 1, segmented, ct))
                            throw new InvalidOperationException("Single projection fell back.");
                }
                else if (!Bf16Projection.TryProject(cpu, w, input, y, rows, segmented, ct))
                    throw new InvalidOperationException("Projection fell back.");
            }, () =>
            {
                for (int p = 0; p < workers; p++)
                {
                    int first = n / 4 * p / workers * 4;
                    int count = n / 4 * (p + 1) / workers * 4 - first;
                    for (int r = 0; r < rows; r++)
                        if (!MemoryMarshal.AsBytes(reference.AsSpan(r * n + first, count)).SequenceEqual(
                            MemoryMarshal.AsBytes(result.AsSpan(first * rows + r * count, count))))
                            throw new InvalidDataException($"Projection mismatch in {name}, shard {p}, row {r}.");
                }
            });
        }

        void Measure(string name, int rows, int n, Action<int, int, CancellationToken> run, Action verify, bool stream = false)
        {
            for (int sample = -2; sample <= samples; sample++)
            {
                long start = Stopwatch.GetTimestamp();
                scheduler.ParallelFor(stream ? workers : n / 4, workers, run);
                double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                verify();
                if (sample <= 0) continue;
                double gb = 2.0 * n * width / ms / 1e6;
                Console.WriteLine($"{name},{workers},{mask},{rows},{n},{width},{sample},{ms:F5},{gb:F4},{gb * rows:F4},{scheduler.HighWaterCompute}");
            }
        }
    }

    private static Vector256<byte> Read(ReadOnlySpan<byte> bytes)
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

    private static async Task Translate(string directory, string sha, int workers, int samples, long mask, int concurrency, int projections, int retained)
    {
        var loader = new ModelLoader(new() { MaxControlledBytes = 7L << 30, ExpectedModelSha256 = sha, MaxCpuConcurrency = workers },
            adapters: new ModelAdapterRegistry(HunyuanTranslationRuntime.Adapter));
        using var scheduler = loader.CpuScheduler;
        using (var model = loader.Load(Path.Combine(directory, "model.safetensors")))
        await using (var runtime = model.CreateInferenceRuntime(new()
            { UseDedicatedWorkers = true, WorkerCount = workers, MaxSessions = workers, MaxQueuedTasks = workers }))
        {
            var sessions = new List<HunyuanTranslationInferenceSession>();
            try
            {
                for (int i = 0; i < concurrency; i++)
                    sessions.Add(runtime.CreateHunyuanTranslationSession(model, new()
                        { MaxNewTokens = 32, MaxProjectionThreads = projections, RetainedKvBlocks = retained }));
                Console.WriteLine("workers,mask,sample,batch_ms,req_s,mean_first_ms,mean_next_ms,mean_request_ms,peak_workers,peak_bytes,sessions,projection_threads,allocated,retained_blocks");
                for (int sample = 0; sample <= samples; sample++)
                {
                    long allocated = GC.GetTotalAllocatedBytes(true);
                    long start = Stopwatch.GetTimestamp();
                    var timings = await Task.WhenAll(sessions.Select(One));
                    double batch = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    allocated = GC.GetTotalAllocatedBytes(true) - allocated;
                    if (sample == 0) continue;
                    Console.WriteLine($"{workers},{mask},{sample},{batch:F3},{concurrency * 1000 / batch:F5}," +
                        $"{timings.Average(t => t.first):F3},{timings.Average(t => t.next):F3},{timings.Average(t => t.total):F3}," +
                        $"{scheduler.HighWaterCompute},{loader.Budget.HighWaterBytes},{concurrency},{projections},{allocated},{retained}");
                }
            }
            finally { foreach (var session in sessions) await session.DisposeAsync(); }
        }
        CheckDrained(scheduler);
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
            throw new InvalidOperationException("Model resources retained.");
    }

    private static async Task<(double first, double next, double total)> One(HunyuanTranslationInferenceSession session)
    {
        long start = Stopwatch.GetTimestamp(), first = 0, last = 0;
        var task = session.Submit(new("Hello, world!"), new() { Streaming = true });
        var ids = new List<int>();
        await foreach (var item in task.Events)
        {
            if (item.IsTerminal) continue;
            last = Stopwatch.GetTimestamp();
            if (first == 0) first = last;
            ids.Add(int.Parse(item.Delta!));
        }
        var done = await task.Completion;
        double total = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (done.Status != InferenceTaskStatus.Completed) throw new InvalidOperationException(done.Error?.Message);
        var output = done.Output!;
        if (output.Text != "你好，世界！" || output.ForcedEos || !output.GeneratedTokenIds.SequenceEqual(ids) ||
            !ids.SequenceEqual(new[] { 17687, 270, 3042, 2853, 120020 }) ||
            output.CacheCount != output.TokenIds.Count - 1 || session.Snapshot.CachedTokenCount != output.CacheCount)
            throw new InvalidDataException("Translation mismatch.");
        return (Stopwatch.GetElapsedTime(start, first).TotalMilliseconds,
            Stopwatch.GetElapsedTime(first, last).TotalMilliseconds / (ids.Count - 1), total);
    }

    private static void CheckDrained(CpuScheduler scheduler)
    {
        if (scheduler.ActiveCompute != 0 || scheduler.QueuedOperations != 0 || scheduler.ParallelOperations != 0)
            throw new InvalidOperationException("CPU resources retained.");
    }
}
