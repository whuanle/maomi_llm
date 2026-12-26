using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

internal static class Program
{
    private const int Line = 64, MiB = 1 << 20, Rounds = 5;

    private static void Main()
    {
        if (!Avx2.IsSupported) throw new PlatformNotSupportedException("AVX2 required.");
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        Console.WriteLine("test,bytes,threads,passes,unit,r1,r2,r3,r4,r5,median");
        Chase(32 * 1024, 16 << 20);
        Chase(512 * 1024, 8 << 20);
        Chase(2 * MiB, 4 << 20);
        Chase(8 * MiB, 4 << 20);
        Chase(128 * MiB, 4 << 20);
        Stream();
    }

    private static void Report(string name, int bytes, int threads, int passes, string unit, double[] values)
    {
        if (values.Any(v => !double.IsFinite(v) || v <= 0))
            throw new InvalidOperationException("Invalid timer sample.");
        var median = values.Order().ElementAt(Rounds / 2);
        Console.WriteLine($"{name},{bytes},{threads},{passes},{unit}," +
            string.Join(",", values.Append(median).Select(v => v.ToString("F6", CultureInfo.InvariantCulture))));
    }

    private static unsafe void Chase(int bytes, int accesses)
    {
        int lines = bytes / Line;
        var order = Enumerable.Range(0, lines).ToArray();
        new Random(1226).Shuffle(order);
        byte* memory = (byte*)NativeMemory.AlignedAlloc((nuint)bytes, Line);
        try
        {
            // One Hamiltonian cycle, including the last line. Its permutation is
            // used only during setup, never to select the next measured load.
            for (int i = 0; i < lines; i++)
                *(nint*)(memory + order[i] * Line) = (nint)(memory + order[(i + 1) % lines] * Line);
            nint first = (nint)(memory + order[0] * Line);
            var samples = new double[Rounds];
            for (int r = -1; r < Rounds; r++)
            {
                long start = Stopwatch.GetTimestamp();
                nint last = Walk(first, accesses);
                long ticks = Stopwatch.GetTimestamp() - start;
                if (last != first) throw new InvalidOperationException("Incomplete pointer walk.");
                if (r >= 0) samples[r] = ticks * 1e9 / Stopwatch.Frequency / accesses;
            }
            Report("chase", bytes, 1, accesses / lines, "ns/access", samples);
        }
        finally
        {
            NativeMemory.AlignedFree(memory);
        }
    }

    // Both the cycle length and the access count are multiples of eight.
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static unsafe nint Walk(nint p, int accesses)
    {
        for (int i = 0; i < accesses; i += 8)
        {
            p = *(nint*)p;
            p = *(nint*)p;
            p = *(nint*)p;
            p = *(nint*)p;
            p = *(nint*)p;
            p = *(nint*)p;
            p = *(nint*)p;
            p = *(nint*)p;
        }
        return p;
    }

    private static unsafe void Stream()
    {
        const int bytes = 256 * MiB, workers = 4, passes = 32;
        const int words = bytes / sizeof(ulong), chunk = words / workers;
        var data = GC.AllocateUninitializedArray<ulong>(words + Line / sizeof(ulong), pinned: true);
        int pad = (int)((Line - ((nuint)Unsafe.AsPointer(ref data[0]) % Line)) % Line) / sizeof(ulong);
        for (int i = 0; i < words; i++) data[pad + i] = (ulong)i + 1;

        // Sample zero warms all workers. Use the wall time spanning the first
        // reader's start to the last reader's finish, excluding the barrier.
        using var barrier = new Barrier(workers);
        var timings = new (long Begin, long End, ulong Sum)[Rounds + 1, workers];
        var threads = new Thread[workers];
        for (int i = 0; i < workers; i++)
        {
            int id = i;
            threads[i] = new Thread(() =>
            {
                ref ulong input = ref data[pad + id * chunk];
                for (int r = 0; r <= Rounds; r++)
                {
                    barrier.SignalAndWait();
                    long begin = Stopwatch.GetTimestamp();
                    ulong total = 0;
                    for (int pass = 0; pass < passes; pass++) total += ReadPartition(ref input, chunk);
                    long end = Stopwatch.GetTimestamp();
                    timings[r, id] = (begin, end, total);
                }
            });
            threads[i].Start();
        }
        foreach (var thread in threads) thread.Join();

        var samples = new double[Rounds];
        for (int r = 0; r <= Rounds; r++)
        {
            long first = long.MaxValue, last = 0;
            for (int i = 0; i < workers; i++)
            {
                var (begin, end, total) = timings[r, i];
                ulong low = (ulong)(i * chunk + 1), high = (ulong)((i + 1) * chunk);
                ulong expected = checked((low + high) * chunk / 2 * passes);
                if (total != expected) throw new InvalidOperationException($"Invalid sum for worker {i}.");
                first = Math.Min(first, begin);
                last = Math.Max(last, end);
            }
            if (r > 0) samples[r - 1] = (double)bytes * passes / (1L << 30) * Stopwatch.Frequency / (last - first);
        }
        Report("stream", bytes, workers, passes, "GiB/s", samples);
    }

    // Each pass reads every byte once. Four independent sums hide add latency.
    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static ulong ReadPartition(ref ulong input, int count)
    {
        Vector256<ulong> a = default, b = default, c = default, d = default;
        for (nuint i = 0; i < (nuint)count; i += 16)
        {
            a = Avx2.Add(a, Vector256.LoadUnsafe(ref input, i));
            b = Avx2.Add(b, Vector256.LoadUnsafe(ref input, i + 4));
            c = Avx2.Add(c, Vector256.LoadUnsafe(ref input, i + 8));
            d = Avx2.Add(d, Vector256.LoadUnsafe(ref input, i + 12));
        }
        return Vector256.Sum(Avx2.Add(Avx2.Add(a, b), Avx2.Add(c, d)));
    }
}
