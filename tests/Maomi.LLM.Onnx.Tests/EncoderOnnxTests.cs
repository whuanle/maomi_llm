using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Onnx;
#if MINILM_PARITY
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
#endif

internal static class EncoderOnnxTests
{
    internal static void Run(string reference, bool fast, bool packed, string modelPath,
        bool bge = false, string? bgeDirectory = null, bool sweep = false)
    {
        if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("ONNX_BENCH_AFFINITY") is string mask)
            Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
        var loader = new ModelLoader(new()
        {
            MaxControlledBytes = (bge ? 384L : 256L) << 20,
            CpuKernels = new() { AllowFp32Accumulation = fast },
            ExpectedModelSha256 = bge
                ? "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35"
                : "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452"
        });
        using var scheduler = loader.CpuScheduler;
        using (var model = loader.LoadOnnxTokens(modelPath))
        {
            long resident = loader.Budget.ReservedBytes;
            try
            {
                using var tooLong = model.CreateSession(1, 513);
                throw new InvalidOperationException("Position overflow accepted.");
            }
            catch (InvalidDataException) { }
            if (loader.Budget.ReservedBytes != resident) throw new InvalidOperationException("Failed binding leaked.");
            Console.WriteLine(sweep
                ? "case,batch,length,sample,ms,allocated,workspace,maxabs,min_cos,top1,sha256"
                : "case,batch,length,ms1,ms2,ms3,allocated,workspace,maxabs,min_cos,top1");
            foreach (var (name, batch) in new[] { ("hello", 1), ("pair", 2), ("medium", 1), ("limit", 1), ("retrieval", 24) })
            {
                long[] Load(string key) => MemoryMarshal.Cast<byte, long>(
                    File.ReadAllBytes(Path.Combine(reference, $"{name}.{key}")).AsSpan()).ToArray();
                var ids = Load("input_ids");
                var maskValues = Load("attention_mask");
                int length = ids.Length / batch;
                OnnxTokenInput[] inputs = [
                    new("token_type_ids", Load("token_type_ids")), new("input_ids", ids), new("attention_mask", maskValues)];
                var expected = MemoryMarshal.Cast<byte, float>(
                    File.ReadAllBytes(Path.Combine(reference, name + ".f32")).AsSpan()).ToArray();
                long createStart = Stopwatch.GetTimestamp();
                using var session = packed ? model.CreatePackedSession(batch, length) : model.CreateSession(batch, length);
                double createMs = Stopwatch.GetElapsedTime(createStart).TotalMilliseconds;
                Console.Error.WriteLine(FormattableString.Invariant($"{name},{createMs:F4},{loader.Budget.ReservedBytes},{loader.Budget.HighWaterBytes}"));
                if (session.UsesPackedWeights != (packed && loader.Kernels.UsesFp32Fma))
                    throw new InvalidOperationException("Unexpected encoder packing policy.");
                if (!session.Output.Shape.SequenceEqual(new[] { batch, length, 384 }) || session.Output.Name != "last_hidden_state" ||
                    expected.Length != session.Output.Elements) throw new InvalidDataException("Invalid hidden state.");
                var actual = new float[expected.Length];
                // Warm the timer as well as inference before measuring thread allocations.
                int warmups = sweep ? name switch { "hello" => 10, "pair" => 3, _ => 1 } : 1;
                long warmStart = Stopwatch.GetTimestamp();
                for (int i = 0; i < warmups; i++) session.Run(inputs, actual);
                _ = Stopwatch.GetElapsedTime(warmStart).TotalMilliseconds;
                var times = new double[3 * warmups];
                long allocated = GC.GetAllocatedBytesForCurrentThread();
                for (int i = 0; i < times.Length; i++)
                {
                    long start = Stopwatch.GetTimestamp();
                    session.Run(inputs, actual);
                    times[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                }
                allocated = GC.GetAllocatedBytesForCurrentThread() - allocated;
                float error = 0;
                for (int i = 0; i < actual.Length; i++) error = Math.Max(error, Math.Abs(expected[i] - actual[i]));
                var pooled = Pool(actual, maskValues, batch, length, bge);
                var oracle = Pool(expected, maskValues, batch, length, bge);
                double cosine = pooled.Zip(oracle, Dot).Min();
                int hits = 0;
                if (name == "retrieval")
                {
#if BGE_PARITY
                    if (bgeDirectory != null) BgeParityTests.Run(bgeDirectory, reference, session, inputs, actual, length);
#endif
#if MINILM_PARITY
                    if (!bge) CheckSafetensors(reference, pooled);
#endif
                    for (int i = 0; i < 12; i++)
                        if (Enumerable.Range(0, 12).MaxBy(j => Dot(pooled[j], pooled[i + 12])) == i) hits++;
                }
                if (sweep)
                {
                    var hash = Convert.ToHexString(SHA256.HashData(MemoryMarshal.AsBytes(actual.AsSpan())));
                    for (int i = 0; i < times.Length; i++)
                        Console.WriteLine(FormattableString.Invariant($"{name},{batch},{length},{i + 1},{times[i]:F4},{allocated},{session.WorkspaceBytes},{error:G8},{cosine:G12},{hits},{hash}"));
                }
                else
                    Console.WriteLine(FormattableString.Invariant($"{name},{batch},{length},{times[0]:F4},{times[1]:F4},{times[2]:F4},{allocated},{session.WorkspaceBytes},{error:G8},{cosine:G12},{hits}"));
                if (allocated != 0) throw new InvalidOperationException($"{name}: allocated {allocated} bytes on the calling thread.");
                if (!(error <= .001f && cosine > .99999) || (name == "retrieval" && hits != 12))
                    throw new InvalidDataException($"Reference mismatch: {name}.");
            }
        }
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0) throw new InvalidOperationException("Resource leak.");
    }

#if MINILM_PARITY
    private static void CheckSafetensors(string reference, double[][] pooled)
    {
        var loader = new ModelLoader(new()
        {
            MaxControlledBytes = 512L << 20,
            ExpectedModelSha256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
        }, adapters: new(MiniLmEmbeddingRuntime.Adapter));
        using var scheduler = loader.CpuScheduler;
        using var model = loader.Load("artifacts/models/embedding/model.safetensors");
        using var session = model.CreateMiniLmEmbeddingSession();
        string[] texts = File.ReadAllLines(Path.Combine(reference, "texts.txt"));
        if (texts.Length != 24) throw new InvalidDataException("Retrieval corpus changed.");
        var native = texts.Select(t => session.Run(t).Vector.Select(v => (double)v).ToArray()).ToArray();
        double minCos = 1;
        for (int i = 0; i < texts.Length; i++)
        {
            if (native[i].Length != 384) throw new InvalidDataException("Native vector size mismatch.");
            minCos = Math.Min(minCos, Dot(native[i], pooled[i]) / Math.Sqrt(Dot(native[i], native[i])));
        }
        int hits = Enumerable.Range(0, 12).Count(i =>
            Enumerable.Range(0, 12).MaxBy(j => Dot(native[j], native[i + 12])) == i);
        Console.Error.WriteLine(FormattableString.Invariant($"Safetensors parity: min_cos={minCos:G15} top1={hits}/12"));
        if (!(minCos > .99999) || hits != 12) throw new InvalidDataException("Safetensors parity failed.");
    }
#endif

    private static double Dot(double[] x, double[] y) => x.Zip(y, (a, b) => a * b).Sum();

    private static double[][] Pool(float[] hidden, long[] mask, int batch, int length, bool cls)
    {
        var output = new double[batch][];
        for (int b = 0; b < batch; b++)
        {
            var row = output[b] = new double[384];
            for (int t = b * length; t < b * length + (cls ? 1 : length); t++)
                if (mask[t] != 0)
                    for (int j = 0; j < row.Length; j++) row[j] += hidden[t * row.Length + j];
            double norm = Math.Sqrt(Dot(row, row));
            for (int j = 0; j < row.Length; j++) row[j] /= norm;
        }
        return output;
    }
}
