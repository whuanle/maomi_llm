#if BGE_PARITY
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Onnx;

internal static class BgeParityTests
{
    private const string Profile = "bge-small-en-v1.5";

    private static void Expect<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new InvalidOperationException($"Expected {typeof(T).Name}.");
    }

    internal static void Run(string directory, string reference, OnnxTokenSession session,
        OnnxTokenInput[] frozen, float[] expectedHidden, int length)
    {
        var vocabulary = File.ReadAllBytes(Path.Combine(directory, "vocab.txt"));
        using var processor = new BgeTextProcessor(Profile, vocabulary);
        CheckBoundaries(processor, vocabulary);
        string[] texts = File.ReadAllLines(Path.Combine(reference, "texts.txt"));
        if (texts.Length != 24 || processor.Dimensions != 384) throw new InvalidDataException("Unexpected BGE data.");
        long[] ids = new long[texts.Length * length], mask = new long[ids.Length], types = new long[ids.Length];
        Array.Fill(ids, -1);
        Array.Fill(mask, -1);
        Array.Fill(types, -1);
        int[] counts = new int[texts.Length];
        for (int i = 0; i < texts.Length; i++)
        {
            int start = i * length;
            counts[i] = processor.Prepare(texts[i], i < 12 ? EmbeddingTextRole.Passage : EmbeddingTextRole.Query,
                ids.AsSpan(start, length), mask.AsSpan(start, length), types.AsSpan(start, length));
        }
        OnnxTokenInput[] feeds = [new("input_ids", ids), new("attention_mask", mask), new("token_type_ids", types)];
        foreach (var feed in feeds)
            if (!feed.Values.Span.SequenceEqual(frozen.Single(f => f.Name == feed.Name).Values.Span))
                throw new InvalidDataException($"BGE tokenizer mismatch: {feed.Name}");
        var hidden = new float[expectedHidden.Length];
        session.Run(feeds, hidden);
        if (!hidden.AsSpan().SequenceEqual(expectedHidden)) throw new InvalidDataException("BGE text input changed output.");

        var loader = new ModelLoader(new()
        {
            MaxControlledBytes = 512L << 20,
            ExpectedModelSha256 = BgeEmbeddingRuntime.Definitions.Single(d => d.Id == Profile).SourceWeightSha256
        }, adapters: new(BgeEmbeddingRuntime.Adapter));
        using var scheduler = loader.CpuScheduler;
        using (var model = loader.Load(Path.Combine(directory, "model.safetensors")))
        using (var passages = model.CreateBgeEmbeddingSession(new() { Role = EmbeddingTextRole.Passage }))
        using (var queries = model.CreateBgeEmbeddingSession(new() { Role = EmbeddingTextRole.Query }))
        {
            var native = new float[texts.Length][];
            var vectors = new float[texts.Length][];
            double minCos = 1, maxAbs = 0;
            for (int i = 0; i < texts.Length; i++)
            {
                var result = (i < 12 ? passages : queries).Run(texts[i]);
                if (result.Truncated || result.TokenCount != counts[i]) throw new InvalidDataException("Token count mismatch.");
                native[i] = result.Vector.ToArray();
                vectors[i] = new float[processor.Dimensions];
                int stride = length * processor.Dimensions;
                processor.Pool(hidden.AsSpan(i * stride, stride), vectors[i]);
                double norm = Dot(vectors[i], vectors[i]);
                if (!(Math.Abs(norm - 1) < 1e-6)) throw new InvalidDataException("Invalid vector norm.");
                minCos = Math.Min(minCos, Dot(native[i], vectors[i]) / Math.Sqrt(Dot(native[i], native[i]) * norm));
                for (int j = 0; j < vectors[i].Length; j++)
                    maxAbs = Math.Max(maxAbs, Math.Abs((double)native[i][j] - vectors[i][j]));
            }
            int top1 = Hits(vectors), nativeTop1 = Hits(native);
            Console.Error.WriteLine(FormattableString.Invariant($"BGE parity: min_cos={minCos:G15} max_abs={maxAbs:G9} ONNX={top1}/12 native={nativeTop1}/12"));
            if (!(minCos > .99999 && maxAbs < .001) || top1 != 12 || nativeTop1 != 12)
                throw new InvalidDataException("BGE native mismatch.");
        }
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
            throw new InvalidOperationException("BGE budget leak.");
    }

    private static double Dot(float[] x, float[] y) => x.Zip(y, (a, b) => (double)a * b).Sum();

    private static int Hits(float[][] vectors) => Enumerable.Range(0, 12).Count(i =>
        Enumerable.Range(0, 12).MaxBy(j => Dot(vectors[j], vectors[i + 12])) == i);

    private static void CheckBoundaries(BgeTextProcessor processor, byte[] vocabulary)
    {
        Expect<InvalidDataException>(() => new BgeTextProcessor(Profile, vocabulary.AsSpan(1)));
        Expect<OperationCanceledException>(() => new BgeTextProcessor(Profile, vocabulary, new(true)));
        long[] ids = new long[512], mask = new long[512], types = new long[512];
        const EmbeddingTextRole raw = EmbeddingTextRole.Raw;
        string full = string.Join(" ", Enumerable.Repeat("hello", 510));
        if (processor.Prepare(full, raw, ids, mask, types) != 512 || ids[511] != 102)
            throw new InvalidDataException("Failed at 512 tokens.");
        Expect<EngineException>(() => processor.Prepare(full + " hello", raw, ids, mask, types));
        Expect<ArgumentException>(() => processor.Prepare("hello", raw, ids.AsSpan(0, 2), mask.AsSpan(0, 2), types.AsSpan(0, 2)));
        Expect<OperationCanceledException>(() => processor.Prepare("", raw, ids, mask, types, new(true)));
        Expect<ArgumentException>(() => processor.Prepare("", raw, ids, ids, types));
        if (ids[511] != 102 || processor.Prepare("[PAD]", raw, ids, mask, types) != 3 ||
            ids[1] != 0 || mask[1] != 1 || mask[3] != 0 || ids[511] != 0)
            throw new InvalidDataException("Invalid literal or padded token.");
        float[] output = new float[384], hidden = new float[768];
        Expect<InvalidDataException>(() => processor.Pool(hidden, output));
        hidden[0] = float.NaN;
        Expect<InvalidDataException>(() => processor.Pool(hidden, output));
        Expect<ArgumentException>(() => processor.Pool(hidden, hidden.AsSpan(0, 384)));
        hidden[0] = 3;
        hidden[1] = 4;
        hidden[384] = 1000;
        processor.Pool(hidden, output);
        if (output[0] != .6f || output[1] != .8f) throw new InvalidDataException("Wrong pooling.");
    }
}
#endif
