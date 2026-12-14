#if BGE_PARITY
using System.Diagnostics;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Onnx;

// The reference contains the 12 passages followed by the 12 retrieval queries.
// Every measured pass starts with the original strings and ends with 24 normalized vectors.
internal static class BgeTextBenchmark
{
    private const string Profile = "bge-small-en-v1.5";
    private const string QueryPrefix = "Represent this sentence for searching relevant passages: ";
    private const int Rows = 24, Width = 384, ReferenceLength = 22;
    private static EmbeddingTextRole Role(int i) => i < Rows / 2 ? EmbeddingTextRole.Passage : EmbeddingTextRole.Query;

    internal static void Run(string graph, string reference, string directory, int rounds)
    {
        if (rounds is < 1 or > 100) throw new ArgumentOutOfRangeException(nameof(rounds));
        if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("ONNX_BENCH_AFFINITY") is string mask)
            Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
        var definition = BgeEmbeddingRuntime.Definitions.Single(d => d.Id == Profile);
        var vocab = File.ReadAllBytes(Path.Combine(directory, "vocab.txt"));
        using var processor = new BgeTextProcessor(Profile, vocab);
        using var tokenizer = BertWordPieceTokenizer.Create(definition, vocab);
        string[] texts = File.ReadAllLines(Path.Combine(reference, "texts.txt"));
        if (texts.Length != Rows) throw new InvalidDataException("Unexpected retrieval corpus.");
        var expected = Reference(reference, processor, texts, out int[] counts);
        var vectors = new float[Rows * Width];
        var loader = new ModelLoader(new()
        {
            MaxControlledBytes = 512L << 20, MaxSessions = 8,
            CpuKernels = new() { AllowFp32Accumulation = true },
            ExpectedModelSha256 = "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"
        });
        var native = new ModelLoader(new()
        {
            MaxControlledBytes = 512L << 20, CpuKernels = new() { AllowFp32Accumulation = true },
            ExpectedModelSha256 = definition.SourceWeightSha256
        }, adapters: new(BgeEmbeddingRuntime.Adapter));
        using var graphCpu = loader.CpuScheduler;
        using var nativeCpu = native.CpuScheduler;
        using (var model = loader.LoadOnnxTokens(graph))
        using (var weights = native.Load(Path.Combine(directory, "model.safetensors")))
        using (var documents = weights.CreateBgeEmbeddingSession(new() { Role = EmbeddingTextRole.Passage, RejectTruncation = true }))
        using (var questions = weights.CreateBgeEmbeddingSession(new() { Role = EmbeddingTextRole.Query, RejectTruncation = true }))
        using (var single = new Batch(model, 1, ReferenceLength))
        using (var fixedBatch = new Batch(model, Rows, ReferenceLength))
        using (var wide = new Batch(model, Rows, 32))
        using (var passages = new Batch(model, 12, counts[..12].Max()))
        using (var queries = new Batch(model, 12, counts[12..].Max()))
        {
            var cases = new (string Name, Batch[] Batches)[]
            {
                ("native_serial", []), ("onnx_serial", Enumerable.Repeat(single, Rows).ToArray()),
                ("onnx_wide", [wide]), ("onnx_mixed", [fixedBatch]), ("onnx_by_role", [passages, queries])
            };
            Console.WriteLine("round,case,active_tokens,slots,tokenize_ms,fill_ms,run_ms,pool_ms,total_ms,caller_bytes,min_cos,max_abs,top1");
            for (int round = 0; round <= rounds; round++)
            for (int index = 0; index < cases.Length; index++)
            {
                var (name, batches) = cases[(round & 1) == 0 ? index : cases.Length - 1 - index];
                int slots = batches.Length == 0 ? counts.Sum() : batches.Sum(b => b.Slots);
                Array.Fill(vectors, float.NaN);
                long tokens = 0, fill = 0, run = 0, pool = 0;
                long allocated = GC.GetAllocatedBytesForCurrentThread();
                long start = Stopwatch.GetTimestamp();
                if (batches.Length == 0)
                {
                    // Native Run owns its tokenizer, worker, pooling and immutable snapshot.
                    for (int i = 0; i < Rows; i++)
                    {
                        var result = (i < 12 ? documents : questions).Run(texts[i]);
                        if (result.TokenCount != counts[i] || result.Truncated) throw new InvalidDataException(name);
                        for (int k = 0; k < Width; k++) vectors[i * Width + k] = result.Vector[k];
                    }
                }
                else
                {
                    int first = 0;
                    foreach (var batch in batches)
                    {
                        long t0 = Stopwatch.GetTimestamp();
                        batch.Encode(tokenizer, texts, first);
                        long t1 = Stopwatch.GetTimestamp();
                        batch.Fill();
                        long t2 = Stopwatch.GetTimestamp();
                        batch.Forward();
                        long t3 = Stopwatch.GetTimestamp();
                        batch.Pool(processor, vectors, first);
                        long t4 = Stopwatch.GetTimestamp();
                        tokens += t1 - t0;
                        fill += t2 - t1;
                        run += t3 - t2;
                        pool += t4 - t3;
                        if (round == 0) batch.CheckInputs(processor, texts, first);
                        first += batch.Size;
                    }
                }
                long elapsed = Stopwatch.GetTimestamp() - start;
                allocated = GC.GetAllocatedBytesForCurrentThread() - allocated;
                var (cos, error, hits) = Compare(vectors, expected);
                if (round == 0) continue;
                static double Ms(long ticks) => ticks * 1000d / Stopwatch.Frequency;
                string phases = batches.Length == 0 ? ",,," :
                    FormattableString.Invariant($"{Ms(tokens):F6},{Ms(fill):F6},{Ms(run):F6},{Ms(pool):F6}");
                Console.WriteLine(FormattableString.Invariant($"{round},{name},{counts.Sum()},{slots},{phases},{Ms(elapsed):F5},{allocated},{cos:G15},{error:G9},{hits}"));
            }
        }
        if (loader.Budget.ReservedBytes != 0 || native.Budget.ReservedBytes != 0 ||
            loader.Budget.ActiveSessions != 0 || native.Budget.ActiveSessions != 0)
            throw new InvalidOperationException("BGE benchmark leaked reservations.");
    }

    private sealed class Batch : IDisposable
    {
        private readonly int _length;
        private readonly int[] _ids, _counts;
        private readonly long[] _input, _mask, _types;
        private readonly OnnxTokenInput[] _feeds;
        private readonly float[] _hidden;
        private readonly OnnxTokenSession _session;
        internal int Size => _counts.Length;
        internal int Slots => _input.Length;

        internal Batch(OnnxTokenModel model, int size, int length)
        {
            _length = length;
            _ids = new int[size * 512];
            _counts = new int[size];
            _input = new long[size * length];
            _mask = new long[_input.Length];
            _types = new long[_input.Length];
            _feeds = [new("input_ids", _input), new("attention_mask", _mask), new("token_type_ids", _types)];
            _hidden = new float[_input.Length * Width];
            _session = model.CreatePackedSession(size, length);
            if (!_session.UsesPackedWeights)
            {
                _session.Dispose();
                throw new NotSupportedException("The benchmark requires packed FP32 projections.");
            }
        }

        // Split the public tokenizer and row formatting for timing. Validate the
        // split against the production Prepare method on every warmup batch.
        internal void Encode(BertWordPieceTokenizer tokenizer, string[] texts, int first)
        {
            for (int i = 0; i < Size; i++)
            {
                string text = texts[first + i];
                if (Role(first + i) == EmbeddingTextRole.Query) text = QueryPrefix + text;
                _counts[i] = tokenizer.Encode(text, _ids.AsSpan(512 * i, 512), true, out _);
                if (_counts[i] > _length) throw new InvalidDataException("Row overflow.");
            }
        }

        internal void Fill()
        {
            for (int i = 0; i < Size; i++)
            {
                int n = _counts[i], offset = i * _length;
                for (int j = 0; j < n; j++) _input[offset + j] = _ids[512 * i + j];
                _input.AsSpan(offset + n, _length - n).Clear();
                _mask.AsSpan(offset, n).Fill(1);
                _mask.AsSpan(offset + n, _length - n).Clear();
            }
            _types.AsSpan().Clear();
        }

        internal void CheckInputs(BgeTextProcessor processor, string[] texts, int first)
        {
            long[] ids = new long[_length], mask = new long[_length], types = new long[_length];
            for (int i = 0; i < Size; i++)
            {
                int n = processor.Prepare(texts[first + i], Role(first + i), ids, mask, types);
                if (n != _counts[i] || !_input.AsSpan(i * _length, _length).SequenceEqual(ids) ||
                    !_mask.AsSpan(i * _length, _length).SequenceEqual(mask) ||
                    !_types.AsSpan(i * _length, _length).SequenceEqual(types))
                    throw new InvalidDataException("Split preprocessing differs from BGE.");
            }
        }

        internal void Forward() => _session.Run(_feeds, _hidden);
        internal void Pool(BgeTextProcessor processor, float[] output, int first)
        {
            int stride = _length * Width;
            for (int i = 0; i < Size; i++)
                processor.Pool(_hidden.AsSpan(i * stride, stride), output.AsSpan((first + i) * Width, Width));
        }
        public void Dispose() => _session.Dispose();
    }

    private static float[] Reference(string reference, BgeTextProcessor processor, string[] texts, out int[] counts)
    {
        byte[] Read(string suffix) => File.ReadAllBytes(Path.Combine(reference, "retrieval." + suffix));
        var hidden = MemoryMarshal.Cast<byte, float>(Read("f32"));
        const int stride = ReferenceLength * Width;
        if (hidden.Length != Rows * stride) throw new InvalidDataException("Invalid ORT hidden state.");
        float[] expected = new float[Rows * Width];
        long[] ids = new long[Rows * ReferenceLength], mask = new long[ids.Length], types = new long[ids.Length];
        counts = new int[Rows];
        for (int i = 0; i < Rows; i++)
        {
            int start = i * ReferenceLength;
            counts[i] = processor.Prepare(texts[i], Role(i), ids.AsSpan(start, ReferenceLength),
                mask.AsSpan(start, ReferenceLength), types.AsSpan(start, ReferenceLength));
            processor.Pool(hidden.Slice(i * stride, stride), expected.AsSpan(i * Width, Width));
        }
        if (!MemoryMarshal.AsBytes(ids.AsSpan()).SequenceEqual(Read("input_ids")) ||
            !MemoryMarshal.AsBytes(mask.AsSpan()).SequenceEqual(Read("attention_mask")) ||
            !MemoryMarshal.AsBytes(types.AsSpan()).SequenceEqual(Read("token_type_ids")))
            throw new InvalidDataException("Unexpected frozen inputs.");
        return expected;
    }

    private static (double Cosine, double Error, int Hits) Compare(float[] actual, float[] expected)
    {
        static double Dot(float[] a, int row, float[] b, int col)
        {
            double sum = 0;
            for (int k = 0; k < Width; k++) sum += (double)a[row * Width + k] * b[col * Width + k];
            return sum;
        }
        double cosine = 1, error = 0;
        int hits = 0;
        for (int i = 0; i < actual.Length; i++) error = Math.Max(error, Math.Abs((double)actual[i] - expected[i]));
        for (int i = 0; i < Rows; i++)
        {
            double norm = Dot(actual, i, actual, i);
            if (!(Math.Abs(norm - 1) < 1e-6)) throw new InvalidDataException("Invalid norm.");
            cosine = Math.Min(cosine, Dot(actual, i, expected, i) / Math.Sqrt(norm * Dot(expected, i, expected, i)));
            if (i >= 12 && Enumerable.Range(0, 12).MaxBy(j => Dot(actual, i, actual, j)) == i - 12) hits++;
        }
        if (!(cosine > .99999 && error < .001) || hits != 12) throw new InvalidDataException("BGE retrieval mismatch.");
        return (cosine, error, hits);
    }
}
#endif
