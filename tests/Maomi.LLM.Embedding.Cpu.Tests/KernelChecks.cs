using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Models;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;

internal static class KernelChecks
{
    internal static void Run()
    {
        CheckWordPieceBound();
        CheckQ8();
        CheckActivation();
        // Include all signed zeros, subnormals, infinities and NaN payloads.
        ushort[] source = Enumerable.Range(0, 65536).Select(i => (ushort)i).ToArray();
        float[] values = new float[source.Length];
        BertWorkspace.ExpandHalf(source, values, true);
        for (int i = 0; i < values.Length; i++)
            if (BitConverter.SingleToInt32Bits(values[i]) != BitConverter.SingleToInt32Bits((float)BitConverter.UInt16BitsToHalf(source[i])))
                throw new InvalidDataException($"Half expansion differs at {i:X4}.");

        var random = new Random(7919);
        int cases = 0;
        foreach (var cpu in new[] { CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }),
            CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }), CpuKernelDispatch.Prepare() })
        foreach (int width in new[] { 32, 384, 512, 1536, 2048 })
        foreach (int rows in Enumerable.Range(1, 11))
        {
            const int stride = 21, columns = 16, offset = 3;
            float[] input = ArrayOf(rows * width), weights = ArrayOf(columns * width);
            float[] expected = Enumerable.Repeat(-987f, rows * stride).ToArray();
            float[] actual = expected.ToArray();
            cpu.Gemm(new ReadOnlyMatrixView(weights, columns, width, width), new ReadOnlyMatrixView(input, rows, width, width),
                new MatrixView(expected.AsSpan(offset), rows, columns, stride));
            EmbeddingProjection.Project(cpu, weights, input, actual, rows, width, stride, offset, columns, default, encoder: true);
            if (!MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
                throw new InvalidDataException($"GEMM differs at {cpu.Mode} FMA={cpu.UsesFma} width={width} rows={rows}.");
            Array.Fill(actual, -987f);
            EmbeddingProjection.Project(cpu, weights, input, actual.AsSpan(offset, (rows - 1) * stride + columns),
                rows, width, stride, 0, columns, default, encoder: true);
            if (!MemoryMarshal.AsBytes(expected.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(actual.AsSpan())))
                throw new InvalidDataException("Strided worker projection mismatch.");
            cases++;
        }
        Console.WriteLine($"PASS {cases} projection cases and {values.Length} half encodings.");
        float[] ArrayOf(int n) => Enumerable.Range(0, n).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        // Large randomized fixtures can trigger a GC during the per-thread
        // allocation probe. Keep the original zero-byte and bitwise checks.
        bool isolated = GC.TryStartNoGCRegion(256L << 20);
        try { CheckAttention(random); }
        finally { if (isolated) GC.EndNoGCRegion(); }
    }

    private static void CheckAttention(Random random)
    {
        float[] ArrayOf(int n) => Enumerable.Range(0, n).Select(_ => random.NextSingle() * 2 - 1).ToArray();
        int attentionCases = 0;
        // Reuse the two largest inputs so the fixtures don't churn the large
        // object heap while checking thread-local allocations in the kernel.
        float[] keyBuffer = new float[2 * 1025 * 128], valueBuffer = new float[keyBuffer.Length];
        void Fill(Span<float> buffer)
        {
            for (int i = 0; i < buffer.Length; i++) buffer[i] = random.NextSingle() * 2 - 1;
        }
        foreach (var cpu in new[] { CpuKernelDispatch.Prepare(), CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }),
                     CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }) })
        foreach (int width in new[] { 32, 64, 128, 15 })
        foreach (var (rows, keys, offset) in new[] {
            (1, 1, 0), (1, 512, 0), (7, 13, 0), (12, 4, 0), (17, 17, 0), (2, 1024, 0), (1, 1025, 0),
            (1, 512, 511), (3, 7, 4), (16, 103, 87), (4, 7, -1) })
        foreach (bool causal in new[] { true, false })
        {
            float[] q = ArrayOf(2 * rows * width);
            int length = 2 * keys * width;
            var k = keyBuffer.AsSpan(0, length);
            var v = valueBuffer.AsSpan(0, length);
            Fill(k);
            Fill(v);
            q[0] = k[0] = float.MaxValue;
            float[] expected = new float[q.Length], actual = new float[q.Length];
            float[] scores = ArrayOf(keys + 3), scratch = scores.ToArray();
            float scale = 1 / MathF.Sqrt(width);
            TransformerKernels.Attention(q, k, v, default, expected, scores, 2, rows, keys, width, offset, causal, scale);
            void Run(CancellationToken ct) =>
                DenseHeadAttention.Run(cpu, q, keyBuffer.AsSpan(0, length), valueBuffer.AsSpan(0, length),
                    actual, scratch, 2, rows, keys, width, causal, scale, ct, offset);
            Run(default);
            long before = GC.GetAllocatedBytesForCurrentThread();
            Run(default);
            long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
            if (allocated != 0 || !Equal(actual, expected) || !Equal(scores, scratch))
                throw new InvalidDataException($"Attention mismatch at {cpu.Mode} {width} {rows} {keys} {causal} offset={offset} " +
                    $"allocated={allocated} outputMatch={Equal(actual, expected)} scoresMatch={Equal(scores, scratch)}");
            try { Run(new(true)); throw new InvalidDataException("Missing cancellation."); }
            catch (OperationCanceledException) { }
            v[^1] = float.NaN;
            try { Run(default); throw new InvalidDataException("Nonfinite attention accepted."); }
            catch (ArgumentException) { }
            attentionCases++;
        }
        Console.WriteLine($"PASS {attentionCases} attention cases including tails, fallback, cancellation and allocation.");
        static bool Equal(float[] x, float[] y) =>
            MemoryMarshal.AsBytes(x.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(y.AsSpan()));
    }

    private static void CheckWordPieceBound()
    {
        // Include overlapping pairs, a longer match, a pair absent at word
        // start, and missing continuations that force whole-word UNK.
        string[] words = ["[PAD]", .. Enumerable.Range(1, 99).Select(i => $"[unused{i}]"),
            "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "b", "c", "abc", "##a", "##b", "##c",
            "##ab", "##bc", "##ca", "##abc", "中", "!"];
        byte[] bytes = Encoding.UTF8.GetBytes(string.Join('\n', words));
        var definition = BgeEmbeddingRuntime.Definitions[0] with
        {
            VocabularySize = words.Length, VocabularySha256 = Convert.ToHexString(SHA256.HashData(bytes))
        };
        using var tokenizer = Maomi.LLM.Runtime.Models.Embedding.Bert.BertWordPieceTokenizer.Create(definition, bytes);
        var pairs = BertWorkspace.ContinuationPairs(words);
        int[] ids = new int[512];
        void Check(string text, string prefix = "")
        {
            int count = tokenizer.Encode(prefix + text, ids, false, out _);
            int bound = BertWorkspace.TokenUpperBound(text, prefix, 512, pairs);
            if (count > bound) throw new InvalidDataException($"WordPiece count {count} exceeds bound {bound}.");
        }
        if (BertWorkspace.TokenUpperBound("aBC aBC", "", 6, pairs) != 6)
            throw new InvalidDataException("Expected two disjoint continuation pairs.");
        foreach (string text in new[] { "ab", "aBCabcABC", "abcz", "[UNK][MASK]aBC", "a\0b\tc!中A\u0301bc",
            new string('a', 101), new string('!', 520), new string('각', 100) })
            Check(text);
        var random = new Random(239);
        const string alphabet = "abcABCz!?\t\0 中é";
        for (int i = 0; i < 512; i++)
        {
            var text = new char[random.Next(513)];
            for (int j = 0; j < text.Length; j++) text[j] = alphabet[random.Next(alphabet.Length)];
            Check(new string(text), i % 2 == 0 ? "abc: " : "A");
        }
    }

    private static void CheckActivation()
    {
        var random = new Random(1021);
        int cases = 0;
        foreach (var cpu in new[] { CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true }), CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }) })
        foreach (bool fast in cpu.UsesFp32Fma ? new[] { false, true } : new[] { false })
        foreach (int width in new[] { 15, 1536, 2048 })
        foreach (int rows in new[] { 1, 2, 3, 4, 5, 11 })
        {
            float[] actual = Enumerable.Range(0, rows * width).Select(_ => random.NextSingle() * 24 - 12).ToArray();
            float[] bias = Enumerable.Range(0, width).Select(_ => random.NextSingle() - 0.5f).ToArray();
            float[] tmp = new float[actual.Length], expected = new float[actual.Length], panel = new float[Math.Min(rows, 4) * width];
            try
            {
                BertWorkspace.Activate(cpu, actual, bias, panel.AsSpan(1), rows, default, fast);
                throw new InvalidDataException("Undersized FFN panel accepted.");
            }
            catch (ArgumentException) { }
            TensorOps.AddBiasRows(actual, bias, tmp, rows, width);
            if (fast) BertFloatMath.Gelu(tmp, expected, default);
            else TransformerKernels.GeluErf(tmp, expected);
            BertWorkspace.Activate(cpu, actual, bias, panel, rows, default, fast);
            if (!MemoryMarshal.AsBytes(actual.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())))
                throw new InvalidDataException("FFN activation differs.");
            try { BertWorkspace.Activate(cpu, actual, bias, panel, rows, new(true), fast); throw new InvalidDataException("Missing cancellation."); }
            catch (OperationCanceledException) { }
            actual[^1] = float.NaN;
            try { BertWorkspace.Activate(cpu, actual, bias, panel, rows, default, fast); throw new InvalidDataException("NaN accepted."); }
            catch (ArgumentException) { }
            actual[^1] = bias[^1] = float.MaxValue;
            try { BertWorkspace.Activate(cpu, actual, bias, panel, rows, default, fast); throw new InvalidDataException("Overflow accepted."); }
            catch (ArithmeticException) { }
            cases++;
        }
        Console.WriteLine($"PASS {cases} FFN activation cases including tails, cancellation, NaN and overflow.");
    }

    private static void CheckQ8()
    {
        var random = new Random(1213);
        int cases = 0;
        foreach (var cpu in new[] { CpuKernelDispatch.Prepare(), CpuKernelDispatch.Prepare(new() { Fma = FmaMode.Disabled }),
                     CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Scalar }) })
        foreach ((int width, int columns, int rows) in new[] { (384, 384, 1), (384, 1536, 7), (1536, 384, 12) })
        {
            var weights = new byte[width / 32 * 34 * columns];
            random.NextBytes(weights);
            ushort[] scales = [0, 0x8000, 1, 0x83ff, 0x0400, 0x3952, 0x91ff, 0x7bff];
            for (int i = 0; i < weights.Length / 34; i++)
                System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(weights.AsSpan(i * 34), scales[i % scales.Length]);
            float[] input = Enumerable.Range(0, rows * width).Select(_ => random.NextSingle() - .5f).ToArray();
            float[] actual = new float[columns * rows], expected = new float[actual.Length], tile = new float[4 * width];
            bool Run(CancellationToken token) => MiniLmQ8.TryProject(cpu, weights, input, actual, tile, rows, width, columns, token);
            if (!Run(default))
            {
                if (cpu.Mode == CpuKernelMode.Avx2 || actual.Any(x => x != 0)) throw new InvalidDataException("Q8 fallback.");
                continue;
            }
            BertWorkspace.Project(cpu, weights, WeightEncoding.Q8_0, input, expected, new float[16 * width],
                rows, width, columns, width / 32 * 34, default);
            long start = GC.GetAllocatedBytesForCurrentThread();
            Run(default);
            if (GC.GetAllocatedBytesForCurrentThread() != start ||
                !MemoryMarshal.AsBytes(actual.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(expected.AsSpan())))
                throw new InvalidDataException("MiniLM Q8 projection changed output or allocated.");
            try { Run(new(true)); throw new InvalidDataException("Missing Q8 cancellation."); }
            catch (OperationCanceledException) { }
            cases++;
        }
        Console.WriteLine($"PASS {cases} AVX2 MiniLM Q8 projections and scalar fallback.");
    }
}
