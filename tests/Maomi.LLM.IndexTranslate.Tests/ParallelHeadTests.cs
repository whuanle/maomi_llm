using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

static partial class Suite
{
    internal static void CheckHeads()
    {
        var cpu = CpuKernelDispatch.Prepare();
        var random = new Random(10439);
        CheckConvolution(random);
        float[] Data(int count, float offset = -.5f)
        {
            var v = new float[count];
            for (int i = 0; i < count; i++) v[i] = (random.NextSingle() + offset) * .125f;
            return v;
        }
        var scalar = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar });
        var before = Data(128 * 128);
        var after = before.ToArray();
        var key = Data(128);
        var delta = Data(128);
        IndexTranslateRows.Decay(scalar, before, .8742f);
        IndexTranslateRows.Decay(cpu, after, .8742f);
        SameBits(before, after, "decay");
        IndexTranslateRows.Update(scalar, before, key, delta);
        IndexTranslateRows.Update(cpu, after, key, delta);
        SameBits(before, after, "rounded products");
        Check.Throws<ArgumentException>(() => IndexTranslateRows.Update(cpu, after, after.AsSpan(0, 128), delta), "alias");
        using var scheduler = new CpuScheduler(4, 0);
        const int stateCount = 16 * 128 * 128;
        var scratch = new float[4 * IndexTranslateBuffers.HeadScratch];
        foreach (int rows in new[] { 4, 5, 7, 8, 9, 37, 63, 64, 65, 103, 129 })
        {
            var mixed = Data(rows * 6144);
            var decay = Data(rows * 16, -1);
            var beta = Data(rows * 16, 0);
            var expected = new float[rows * 2048];
            var state = new float[stateCount];
            IndexTranslateModel.ChunkHeads(scalar, mixed, decay, beta, expected, state, scratch, rows, 0, 16, default);
            foreach (int threads in new[] { 2, 3, 4 })
            {
                using var stop = new CancellationTokenSource();
                bool interrupt = rows == 129 && threads == 4;
                var heads = new IndexTranslateParallelHeads(scheduler, threads, cpu, interrupt ? item =>
                {
                    // Cancel after admission while all buffers are pinned. A timer
                    // can fire after a faster implementation has already returned.
                    if (!interrupt) return ThreadPool.UnsafeQueueUserWorkItem(item, preferLocal: false);
                    interrupt = false;
                    stop.Cancel();
                    return false;
                } : null);
                var actual = new float[expected.Length];
                var next = new float[stateCount];
                Array.Fill(actual, float.NaN);
                Array.Fill(scratch, float.NaN);
                bool Run(CancellationToken ct) => heads.TryChunk(mixed, decay, beta, actual, next, scratch, rows, ct);
                Check.True(!Run(default), "caller must hold permit");
                scheduler.Execute(ct =>
                {
                    Check.Throws<OperationCanceledException>(() => Run(new(true)), "cancel before dispatch");
                    if (rows == 129 && threads == 4)
                    {
                        Check.Throws<OperationCanceledException>(() => Run(stop.Token), "cancel after admission");
                        Check.Equal(1, scheduler.ActiveCompute, "cancel joined all head workers");
                        Array.Clear(next);
                        Array.Fill(actual, float.NaN);
                    }
                    Check.Throws<ArgumentException>(() => heads.TryChunk(mixed, decay, beta, mixed.AsSpan(0, actual.Length),
                        next, scratch, rows, ct), "aliased output");
                    Check.True(Run(ct), "parallel heads");
                });
                SameBits(expected, actual, "head output");
                SameBits(state, next, "head state");
                Check.Equal(0, scheduler.ActiveCompute, "helpers joined");
            }
        }
        foreach (int threads in new[] { 2, 3, 4 })
        {
            var heads = new IndexTranslateParallelHeads(scheduler, threads, cpu);
            var state = Data(stateCount);
            var next = state.ToArray();
            for (int step = 0; step < 5; step++)
            {
                var mixed = Data(6144);
                var decay = Data(16, -1);
                var beta = Data(16, 0);
                var expected = new float[2048];
                var actual = new float[2048];
                IndexTranslateModel.RecurrentHeads(scalar, mixed, decay, beta, expected, state, 0, 16, default);
                scheduler.Execute(ct =>
                {
                    Check.Throws<OperationCanceledException>(() => heads.TryRecurrent(mixed, decay, beta, actual,
                        next, new(true)), "recurrent cancellation");
                    Check.True(heads.TryRecurrent(mixed, decay, beta, actual, next, ct), "recurrent admission");
                });
                SameBits(expected, actual, "recurrent output");
                SameBits(state, next, "recurrent state");
                Check.Equal(0, scheduler.ActiveCompute, "recurrent helpers joined");
            }
        }
        Console.WriteLine("PASS recurrent arithmetic and 2/3/4-way head partitions across chunk boundaries");
    }

    private static void CheckConvolution(Random random)
    {
        const int width = 6144;
        byte[] bytes = new byte[width * 8];
        random.NextBytes(bytes);
        for (int i = 1; i < bytes.Length; i += 2) bytes[i] = (byte)((bytes[i] & 0x83) | 0x3c);
        float[] weights = new float[4 * width], packed = new float[weights.Length];
        Maomi.LLM.Runtime.Kernels.Scalar.BFloat16Kernels.Decode(bytes, weights);
        bool vector = System.Runtime.Intrinsics.X86.Avx2.IsSupported;
        if (vector)
        {
            IndexTranslateConvolution.Unpack(bytes, packed, default);
            for (int c = 0; c < width; c++)
                for (int t = 0; t < 4; t++)
                    Check.Equal(weights[c * 4 + t], packed[t * width + c], "tap-major BF16");
        }
        foreach (int rows in new[] { 1, 2, 3, 4, 37, 103 })
        {
            var raw = new float[rows * width];
            for (int i = 0; i < raw.Length; i++) raw[i] = random.NextSingle() - .5f;
            var expected = new float[(rows + 3) * width];
            for (int r = 0; r < rows + 3; r++)
            for (int c = 0; c < width; c++)
            {
                float sum = 0;
                for (int t = 0; t < 4; t++)
                {
                    int at = r + t - 3;
                    sum += ((uint)at < (uint)rows ? raw[at * width + c] : 0) * weights[c * 4 + t];
                }
                expected[r * width + c] = sum;
            }
            var actual = new float[expected.Length];
            if (vector)
            {
                IndexTranslateConvolution.Prefill(raw, packed, actual, default);
                SameBits(expected, actual, "convolution including diagnostic padding");
            }
            var history = new float[4 * width];
            for (int r = 0; r < rows; r++)
                IndexTranslateConvolution.Advance(raw.AsSpan(r * width, width), weights, history,
                    actual.AsSpan(r * width, width));
            SameBits(expected.AsSpan(0, raw.Length), actual.AsSpan(0, raw.Length), "incremental convolution");
        }
    }

    private static void SameBits(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, string label) =>
        Check.True(MemoryMarshal.AsBytes(expected).SequenceEqual(MemoryMarshal.AsBytes(actual)), label);

    internal static void CrossChunk(string export, string hashes)
    {
        var loader = Loader(permits: 4);
        using var scheduler = loader.CpuScheduler;
        var trace = new CrossChunkTrace(hashes);
        using (var model = loader.Load(Path.Combine(export, "model.safetensors")))
        using (var session = IndexTranslateTranslationSession.Create(model, new() { MaxNewTokens = 3, ReuseLinearState = true }, trace))
        {
            var result = session.Run(new(string.Join(' ', Enumerable.Repeat("The train arrives at noon.", 12))));
            Check.Equal(103, result.InputTokenCount, "cross-chunk prompt");
            Check.Equal(3, result.GeneratedTokenCount, "two decode steps");
            Check.Equal(165, trace.Count, "frozen outputs");
        }
        Check.Equal(0L, loader.Budget.ReservedBytes, "released");
        Console.WriteLine("PASS 165 frozen hashes for 103-token prefill and both decode steps");
    }

    private sealed class CrossChunkTrace(string file) : IIndexTranslateTrace
    {
        private readonly HashSet<string> _remaining = File.ReadLines(file).Skip(1).ToHashSet(StringComparer.Ordinal);
        internal int Count { get; private set; }

        public void ForwardState(int past, int rows, int layer, string kind, ReadOnlySpan<float> values, bool tokenMajor)
        {
            if (kind is "recurrent_states" or "conv_states")
                ForwardOutput(past, layer, kind == "conv_states" ? "conv" : "recurrent", values);
        }

        public void ForwardOutput(int past, int layer, string kind, ReadOnlySpan<float> values)
        {
            string hash = Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(values)));
            var key = $"{past},{layer},{kind},{values.Length},{hash}";
            Check.True(_remaining.Remove(key), "unexpected or repeated F32 output " + key);
            Count++;
        }
    }
}
