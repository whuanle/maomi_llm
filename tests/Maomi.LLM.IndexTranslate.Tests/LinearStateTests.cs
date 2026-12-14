using System.Diagnostics;
using System.Globalization;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

static partial class Suite
{
    internal static void StateContracts(string export, string output)
    {
        Directory.CreateDirectory(output);
        var loader = Loader(permits: 4);
        using var scheduler = loader.CpuScheduler;
        var path = Path.Combine(export, "model.safetensors");
        long resident;
        using (var model = loader.Load(path))
        {
            resident = model.ControlledBytes;
            Check.Throws<ArgumentOutOfRangeException>(() => model.CreateIndexTranslateTranslationSession(
                new() { RetainedKvBlocks = -1 }), "negative KV retention");
            foreach (int limit in new[] { 0, 5 })
                Check.Throws<ArgumentOutOfRangeException>(() => model.CreateIndexTranslateTranslationSession(
                    new() { ReuseLinearState = true, MaxRetainedLinearStates = limit }), "invalid retention limit");
            using var records = new StreamWriter(Path.Combine(output, "state.jsonl"));
            IndependentAndFailures(model, records, reuse: true);
            Check.Equal(resident, loader.Budget.ReservedBytes, "one idle pair within resident allowance");
            using var session = model.CreateIndexTranslateTranslationSession(new() { ReuseLinearState = true, RetainedKvBlocks = 3 });
            model.Dispose();
            Check.Equal("你好，世界！", session.Run(new("Hello, world!")).Text, "live session after owner close");
        }
        Check.Equal(0L, loader.Budget.ReservedBytes, "model and idle pair released");
        Check.Equal(0, scheduler.ActiveCompute, "all workers joined");
        Admission(path, resident, output);
    }

    internal static void CheckState()
    {
        CheckConcurrentState();
        using var pool = new IndexTranslateStatePool();
        long start = GC.GetAllocatedBytesForCurrentThread();
        var first = new IndexTranslateLinearState(pool);
        long cold = GC.GetAllocatedBytesForCurrentThread() - start;
        Check.True(cold >= IndexTranslateLinearState.RawBytes && (ulong)cold < IndexTranslateStatePool.Allowance, "idle allowance");
        FillState(first, 23);
        var second = new IndexTranslateLinearState(pool);
        AssertState(second, 0);
        FillState(second, 77);
        AssertState(first, 23);
        first.Dispose();
        AssertState(second, 77);
        start = GC.GetAllocatedBytesForCurrentThread();
        var next = new IndexTranslateLinearState(pool);
        Check.True(GC.GetAllocatedBytesForCurrentThread() - start < 1024, "warm reuse");
        AssertState(next, 0);
        FillState(next, 1);
        first.Dispose();
        Check.Throws<ObjectDisposedException>(() => first.Conv(0), "expired lease");
        AssertState(next, 1);
        next.Dispose();
        second.Dispose();
        using var reused = new IndexTranslateLinearState(pool);
        AssertState(reused, 0);
        start = GC.GetAllocatedBytesForCurrentThread();
        using var overflow = new IndexTranslateLinearState(pool);
        Check.True(GC.GetAllocatedBytesForCurrentThread() - start >= IndexTranslateLinearState.RawBytes, "only one retained pair");
        pool.Dispose();
        overflow.Dispose();
        Check.Throws<ObjectDisposedException>(() => new IndexTranslateLinearState(pool), "no resurrection");
        Console.WriteLine($"PASS exclusive zeroed linear state, capacity, double release and teardown. Cold allocation {cold} B.");
    }

    private static void CheckConcurrentState()
    {
        using var pool = new IndexTranslateStatePool();
        var states = Enumerable.Range(0, 5).Select(_ => new IndexTranslateLinearState(pool, 4)).ToArray();
        for (int i = 0; i < states.Length; i++) FillState(states[i], i + 1);
        for (int i = 0; i < states.Length; i++) AssertState(states[i], i + 1);
        Parallel.ForEach(states, s => s.Dispose());
        long bytes = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 4; i++) states[i] = new IndexTranslateLinearState(pool, 4);
        Check.True(GC.GetAllocatedBytesForCurrentThread() - bytes < 4096, "four simultaneous warm borrows");
        bytes = GC.GetAllocatedBytesForCurrentThread();
        using var overflow = new IndexTranslateLinearState(pool, 4);
        Check.True(GC.GetAllocatedBytesForCurrentThread() - bytes >= IndexTranslateLinearState.RawBytes, "hard capacity");
        for (int i = 0; i < 4; i++) { AssertState(states[i], 0); states[i].Dispose(); }
        pool.Dispose();
        overflow.Dispose();
        Check.Throws<ObjectDisposedException>(() => new IndexTranslateLinearState(pool, 4), "late return after closure");
    }

    private static void FillState(IndexTranslateLinearState state, float value)
    {
        for (int i = 0; i < 18; i++)
        {
            state.Conv(i).Fill(value);
            state.Recurrent(i).Fill(value);
        }
    }

    private static void AssertState(IndexTranslateLinearState state, float value)
    {
        for (int i = 0; i < 18; i++)
            Check.True(state.Conv(i).IndexOfAnyExcept(value) < 0 && state.Recurrent(i).IndexOfAnyExcept(value) < 0, "state contents");
    }

    internal static void BenchmarkState(string export)
    {
        CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
        if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
            Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
        Console.WriteLine("case,order,reuse,acquire_ms,write_ms,clear_ms,request_ms,managed_bytes,gen2,peak,kv_blocks");
        using var pool = new IndexTranslateStatePool();
        const string order = "ABBABAAB";
        for (int i = -2; i < 4 * order.Length; i++)
        {
            bool reuse = i < 0 ? i == -1 : order[i % order.Length] == 'B';
            int gen = GC.CollectionCount(2);
            long bytes = GC.GetAllocatedBytesForCurrentThread();
            long start = Stopwatch.GetTimestamp();
            var state = new IndexTranslateLinearState(reuse ? pool : null);
            long acquired = Stopwatch.GetTimestamp();
            FillState(state, 1);
            long written = Stopwatch.GetTimestamp();
            state.Dispose();
            long end = Stopwatch.GetTimestamp();
            bytes = GC.GetAllocatedBytesForCurrentThread() - bytes;
            if (i < 0) continue;
            double acquire = Stopwatch.GetElapsedTime(start, acquired).TotalMilliseconds;
            double write = Stopwatch.GetElapsedTime(acquired, written).TotalMilliseconds;
            double clear = Stopwatch.GetElapsedTime(written, end).TotalMilliseconds;
            Console.WriteLine($"arrays,{i + 1},{reuse},{acquire:F5},{write:F5},{clear:F5},,{bytes},{GC.CollectionCount(2)-gen},,");
        }
        pool.Dispose();
        var loader = Loader(permits: 4);
        using var scheduler = loader.CpuScheduler;
        using (var model = loader.Load(Path.Combine(export, "model.safetensors")))
        using (var a = model.CreateIndexTranslateTranslationSession())
        using (var b = model.CreateIndexTranslateTranslationSession(new() { ReuseLinearState = true }))
        using (var c = model.CreateIndexTranslateTranslationSession(new() { ReuseLinearState = true, RetainedKvBlocks = 3 }))
        {
            IndexTranslateTranslationRequest[] requests = [new("The train arrives at noon."), new("Hello, world!")];
            var reference = requests.Select(r => a.Run(r)).ToArray();
            Verify(b.Run(requests[0]), reference[0]);
            Verify(b.Run(requests[1]), reference[1]);
            Verify(c.Run(requests[0]), reference[0]);
            Verify(c.Run(requests[1]), reference[1]);
            int index = 0;
            // All six permutations, followed by the reverse order.
            const string schedule = "ABCBACCABACBCBABCA";
            foreach (char variant in schedule.Concat(schedule.Reverse()))
            {
                bool reuse = variant != 'A';
                var session = variant == 'A' ? a : variant == 'B' ? b : c;
                for (int i = 0; i < requests.Length; i++)
                {
                    int gen = GC.CollectionCount(2);
                    long bytes = GC.GetTotalAllocatedBytes(true);
                    long start = Stopwatch.GetTimestamp();
                    var result = session.Run(requests[i]);
                    double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    bytes = GC.GetTotalAllocatedBytes(true) - bytes;
                    Verify(result, reference[i]);
                    Console.WriteLine($"translation{i},{++index},{reuse},,,,{ms:F3},{bytes},{GC.CollectionCount(2)-gen},{scheduler.HighWaterCompute},{(variant == 'C' ? 3 : 0)}");
                }
            }
        }
        Check.Equal(0L, loader.Budget.ReservedBytes, "final controlled bytes");
        Check.Equal(0, loader.Budget.ActiveSessions, "final sessions");
        Check.Equal(0, scheduler.ActiveCompute, "final workers");

        static void Verify(IndexTranslateTranslationResult actual, IndexTranslateTranslationResult expected)
        {
            Check.Sequence(expected.TokenIds, actual.TokenIds, "all token IDs");
            Check.Equal(expected.Text, actual.Text, "text");
            Check.Equal(expected.ForcedEos, actual.ForcedEos, "EOS policy");
            Check.Equal(expected.CacheCount, actual.CacheCount, "cache");
        }
    }
}
