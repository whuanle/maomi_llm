using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Onnx;

internal static class TokenTests
{
    private static void Check(bool condition)
    {
        if (!condition) throw new InvalidOperationException("Token graph assertion failed.");
    }

    private static void Expect<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new InvalidOperationException($"Expected {typeof(T).Name}.");
    }

    internal static void Run()
    {
        string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", name + ".onnx");
        foreach (var mode in new[] { "scalar", "strict", "fast" })
        {
            var loader = new ModelLoader(new()
            {
                MaxSessions = 2,
                CpuKernels = new()
                {
                    Mode = mode == "scalar" ? CpuKernelMode.Scalar : CpuKernelMode.Auto,
                    AllowFp32Accumulation = mode == "fast"
                }
            });
            using var scheduler = loader.CpuScheduler;
            VerifyPacking(loader, Fixture("tokens"));
            VerifySharedPlan(loader, Fixture("tokens"));
            VerifyAttention(loader, Fixture("token_attention"), false);
            VerifyAttention(loader, Fixture("token_attention_broadcast"), true);
            foreach (string variant in new[] { "scaled", "plain", "shared", "export" })
                VerifyContext(loader, Fixture("token_context_" + variant), variant);
            Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0);
            Expect<NotSupportedException>(() => loader.LoadOnnxTokens(Fixture("channels")));
            Expect<OperationCanceledException>(() => loader.LoadOnnxTokens(Fixture("tokens"), new(true)));
            using (var mask = loader.LoadOnnxTokens(Fixture("token_mask")))
            using (var session = mask.CreateSession(2, 3))
            {
                float[] output = new float[18];
                session.Run([new("mask", new long[] { 0, 1, 2, -1, 0, 0 })], output);
                Check(output.SequenceEqual([0f, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0]));
            }
            foreach (bool shared in new[] { false, true })
            {
                using var model = loader.LoadOnnxTokens(Fixture(shared ? "tokens_shared" : "tokens"));
                Check(model.InputNames.SequenceEqual(["ids", "mask", "types"]));
                Expect<ArgumentOutOfRangeException>(() => model.CreateSession(1, 0));
                Expect<OperationCanceledException>(() => model.CreateSession(1, 2, new(true)));
                Expect<InvalidDataException>(() => model.CreateSession(int.MaxValue, 2));
                using var one = model.CreateSession(1, 1);
                long reserved = loader.Budget.ReservedBytes;
                for (int length = 1; length <= 7; length++)
                {
                    using var other = model.CreateSession(2, length);
                    Verify(other, 2 * length, shared);
                    Expect<EngineException>(() => model.CreateSession(1, 1));
                }
                Check(loader.Budget.ReservedBytes == reserved && loader.Budget.ActiveSessions == 1);
                model.Dispose();
                Expect<ObjectDisposedException>(() => model.CreateSession(1, 1));
                Verify(one, 1, shared);
                one.Dispose();
                Expect<ObjectDisposedException>(() => one.Run([], []));
            }
            Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0);
        }

        var limited = new ModelLoader(new() { MaxControlledBytes = 30 << 20 });
        using var cpu = limited.CpuScheduler;
        using (var model = limited.LoadOnnxTokens(Fixture("tokens")))
        {
            long before = limited.Budget.ReservedBytes;
            Expect<EngineException>(() => model.CreateSession(1, 1));
            Check(before == limited.Budget.ReservedBytes);
        }
        Check(limited.Budget.ReservedBytes == 0);
        Console.WriteLine("PASS token bindings, Gather, attention, mask, projection tails, shared weights, budget fallback, lifetime, failures and allocation.");
    }

    private static void VerifyPacking(ModelLoader loader, string path)
    {
        var budget = loader.Budget;
        using var model = loader.LoadOnnxTokens(path);
        long resident = budget.ReservedBytes;
        Expect<OperationCanceledException>(() => model.CreatePackedSession(1, 1, new(true)));
        long sessionBytes;
        using (var direct = model.CreateSession(1, 1))
        {
            Check(!direct.UsesPackedWeights);
            sessionBytes = budget.ReservedBytes - resident;
        }
        // Optional panels may use only headroom left after the session is admitted.
        using (budget.Reserve(budget.CapacityBytes - resident - sessionBytes - (16 << 20)))
        using (var pressured = model.CreatePackedSession(1, 1))
        {
            Check(!pressured.UsesPackedWeights || loader.Kernels.UsesFp32Fma);
            Verify(pressured, 1, false);
        }
        Check(budget.ReservedBytes == resident);
        bool expected = loader.Kernels.UsesFp32Fma;
        using (var transient = model.CreatePackedSession(1, 1))
        {
            Check(transient.UsesPackedWeights == expected);
            Check(!expected || budget.ReservedBytes > resident + sessionBytes);
        }
        Check(budget.ReservedBytes == resident);
        using var one = model.CreatePackedSession(1, 1);
        Check(one.UsesPackedWeights == expected);
        long cache = budget.ReservedBytes - resident - sessionBytes;
        Check(expected ? cache >= 3 * 32 * sizeof(float) : cache == 0);
        using (var plain = model.CreateSession(1, 1))
            Check(!plain.UsesPackedWeights && budget.ReservedBytes == resident + cache + 2 * sessionBytes);
        using var two = model.CreatePackedSession(2, 7);
        Check(two.UsesPackedWeights == expected);
        long reserved = budget.ReservedBytes;
        Check(reserved == resident + cache + sessionBytes + (8 << 20) + 512 + two.WorkspaceBytes);
        Expect<EngineException>(() => model.CreatePackedSession(1, 1));
        model.Dispose();
        Expect<ObjectDisposedException>(() => model.CreatePackedSession(1, 1));
        Check(budget.ReservedBytes == reserved);
        Verify(one, 1, false);
        Verify(two, 14, false);
    }

    private static void VerifySharedPlan(ModelLoader loader, string path)
    {
        var budget = loader.Budget;
        using var model = loader.LoadOnnxTokens(path);
        using var one = model.CreateSession(1, 3);
        long oneSession = budget.ReservedBytes;
        using var two = model.CreateSession(1, 3);
        Check(budget.ReservedBytes - oneSession == two.WorkspaceBytes + 512);
        Verify(one, 3, false);
        Verify(two, 3, false);
        two.Dispose();
        Check(budget.ReservedBytes == oneSession);
        model.Dispose();
        Verify(one, 3, false);
        one.Dispose();
        Check(budget.ReservedBytes == 0);
    }

    private static void VerifyAttention(ModelLoader loader, string file, bool broadcast)
    {
        using var model = loader.LoadOnnxTokens(file);
        foreach (int length in new[] { 1, 7, 8, 15, 16, 17, 32, 33 })
        {
            using var session = model.CreatePackedSession(2, length);
            Check(!session.UsesPackedWeights);
            var ids = Enumerable.Range(0, 2 * length).Select(i => (long)((i * 3 + i / length) % 7)).ToArray();
            var actual = new float[4 * length * length];
            session.Run([new("ids", ids)], actual);
            var scores = new double[length];
            static double Value(long id, int head, int k) => ((id * 16 + head * 8 + k) % 13 - 6) / 4d;
            for (int b = 0; b < 2; b++)
            for (int h = 0; h < 2; h++)
            for (int q = 0; q < length; q++)
            {
                double sum = 0;
                for (int j = 0; j < length; j++)
                {
                    double dot = 0;
                    for (int k = 0; k < 8; k++)
                        dot += Value(ids[b * length + q], h, k) * Value(ids[b * length + j], broadcast ? 0 : h, k);
                    sum += scores[j] = Math.Exp(dot);
                }
                int offset = ((b * 2 + h) * length + q) * length;
                for (int j = 0; j < length; j++) Check(Math.Abs(actual[offset + j] - scores[j] / sum) < 1e-6);
            }
        }
    }

    private static void VerifyContext(ModelLoader loader, string file, string variant)
    {
        using var model = loader.LoadOnnxTokens(file);
        foreach (int length in new[] { 112, 128, 129, 144 })
        {
            using var session = model.CreateSession(2, length);
            bool fused = loader.Kernels.UsesFp32Fma && length >= 128 && length % 16 == 0 &&
                variant is "scaled" or "plain";
            // An unfused graph needs separate input and output matrices for Softmax.
            Check((session.WorkspaceBytes < 8 * length * length * sizeof(float)) == fused);
            var ids = Enumerable.Range(0, 2 * length).Select(i => (long)((3 * i + i / length) % 7)).ToArray();
            var mask = Enumerable.Range(0, ids.Length).Select(i => i % 5 == 2 ? -10000L : -(i % 3)).ToArray();
            OnnxTokenInput[] feeds = [new("ids", ids), new("mask", mask)];
            var output = new float[session.Output.Elements];
            session.Run(feeds, output);
            long start = GC.GetAllocatedBytesForCurrentThread();
            session.Run(feeds, output);
            long allocated = GC.GetAllocatedBytesForCurrentThread() - start;
            if (allocated != 0) throw new InvalidOperationException($"{variant}/{length}: {allocated} bytes allocated.");
            static double Element(long id, int h, int k) => ((id * 32 + h * 16 + k) % 13 - 6) / 8d;
            var weights = new double[length];
            for (int b = 0; b < 2; b++)
            for (int h = 0; h < 2; h++)
            for (int q = 0; q < length; q++)
            {
                double total = 0;
                for (int j = 0; j < length; j++)
                {
                    double dot = 0;
                    for (int k = 0; k < 16; k++)
                        dot += Element(ids[b * length + q], h, k) * Element(ids[b * length + j], h, k);
                    long bias = mask[b * length + j] * (variant == "plain" ? ids[b * length + q] : 1);
                    total += weights[j] = Math.Exp(dot / (variant == "plain" ? 1 : 3) + bias);
                }
                int row = (b * 2 + h) * length + q;
                if (variant == "export")
                {
                    for (int j = 0; j < length; j++)
                        Check(Math.Abs(output[row * length + j] - weights[j] / total) < 1e-6);
                    continue;
                }
                for (int k = 0; k < 16; k++)
                {
                    double sum = 0;
                    for (int j = 0; j < length; j++) sum += weights[j] * Element(ids[b * length + j], h, k);
                    double error = Math.Abs(output[row * 16 + k] - sum / total * (variant == "shared" ? 4 : 3));
                    if (!(error < 2e-6)) throw new InvalidOperationException($"{variant}/{length}/{row}/{k}: error {error}.");
                }
            }
        }
    }

    private static void Verify(OnnxTokenSession session, int count, bool shared)
    {
        long[] ids = new long[count], mask = new long[count], types = new long[count];
        OnnxTokenInput[] feeds = [new("mask", mask), new("types", types), new("ids", ids)];
        Check(session.Inputs.Count == 3 && session.Output.Elements == count * 32);
        float[] output = new float[session.Output.Elements];
        Array.Fill(output, -99f);
        Expect<OperationCanceledException>(() => session.Run(feeds, output, new(true)));
        Expect<ArgumentException>(() => session.Run(feeds, output.AsSpan(1)));
        Expect<ArgumentException>(() => session.Run(feeds.AsSpan(1), output));
        Expect<ArgumentException>(() => session.Run([feeds[0], feeds[0], feeds[2]], output));
        Expect<ArgumentException>(() => session.Run([feeds[0], feeds[1], new("unknown", ids)], output));
        Expect<ArgumentException>(() => session.Run([feeds[0], feeds[1], new("ids", ids.AsMemory(1))], output));
        ids[^1] = long.MaxValue;
        Expect<OverflowException>(() => session.Run(feeds, output));
        ids[^1] = -6;
        Expect<InvalidDataException>(() => session.Run(feeds, output));
        ids[^1] = 5;
        Expect<InvalidDataException>(() => session.Run(feeds, output));
        Check(output.All(v => v == -99));
        for (int i = 0; i < count; i++)
        {
            ids[i] = i % 5 - 5;
            mask[i] = (i + 1) % 2;
            types[i] = (i + 1) % 3;
        }
        session.Run(feeds, output);
        long start = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10; i++) session.Run(feeds, output);
        Check(GC.GetAllocatedBytesForCurrentThread() == start);
        for (int i = 0; i < count; i++)
            for (int c = 0; c < 32; c++)
            {
                long sum = 0;
                for (int j = 0; j < 3; j++)
                    sum += (3 * (i % 5 + types[i]) + 2 * j) * mask[i] * ((j * 32 + c) % 9 - 4);
                Check(output[i * 32 + c] == (shared ? 2 : 1) * sum + c - 10);
            }
    }
}
