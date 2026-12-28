using System.Globalization;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Models.Embedding;

internal static class MathChecks
{
    private static void WordPieceIndex()
    {
        var words = Enumerable.Range(0, 65536).Select(i => "w" + i.ToString(CultureInfo.InvariantCulture)).ToArray();
        words[0] = "[PAD]";
        words[100] = "[UNK]";
        words[101] = "[CLS]";
        words[102] = "[SEP]";
        words[103] = "[MASK]";
        BertWordPieceTokenizer Create()
        {
            byte[] data = Encoding.UTF8.GetBytes(string.Join('\n', words));
            var definition = BgeEmbeddingRuntime.Definitions[0] with
            {
                VocabularySize = words.Length,
                VocabularySha256 = Convert.ToHexString(SHA256.HashData(data))
            };
            return BertWordPieceTokenizer.Create(definition, data);
        }

        using var tokenizer = Create();
        Span<int> ids = stackalloc int[512];
        for (int first = 0; first < words.Length; first += 256)
        {
            string text = string.Join(" ", words, first, 256) + " notinthevocab";
            int count = tokenizer.Encode(text, ids, true, out bool truncated);
            if (truncated || count != 259 || ids[0] != 101 || ids[257] != 100 || ids[258] != 102)
                throw new InvalidDataException("WordPiece special token mismatch.");
            for (int i = 0; i < 256; i++)
                if (ids[i + 1] != first + i) throw new InvalidDataException($"Wrong WordPiece ID for {words[first + i]}.");
        }
        foreach (int duplicate in new[] { 0, 65534 })
        {
            words[^1] = words[duplicate];
            try { using var invalid = Create(); throw new InvalidDataException("Accepted duplicate WordPiece token."); }
            catch (EngineException ex) when (ex.Code == EngineError.InvalidModelSchema) { }
        }
        Console.WriteLine("PASS WordPiece IDs 0..65535, misses and duplicates");
    }

    internal static void Run()
    {
        WordPieceIndex();
        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        if (!PackedProjection.Supported(cpu))
        {
            Console.WriteLine("Skipped AVX2/FMA fixtures on unsupported machine.");
            return;
        }
        var avx2 = CpuKernelDispatch.Prepare(new() { Mode = CpuKernelMode.Avx2, AllowFp32Accumulation = true });
        if (cpu.UsesFp32Avx512 != Avx512F.IsSupported || avx2.UsesFp32Avx512 ||
            CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true, Fma = FmaMode.Disabled }).UsesFp32Avx512 ||
            CpuKernelDispatch.Prepare().UsesFp32Avx512)
            throw new InvalidDataException("FP32 AVX-512 dispatch mismatch.");
        var rng = new Random(1226);
        int compared = 0;
        foreach (int width in new[] { 1, 7, 32, 64, 383, 384, 385, 512, 1536, 2048 })
        foreach (int columns in new[] { 16, 32, 48, 64, 80, 96, 112 })
        {
            int stride = columns + 5;
            var weights = Enumerable.Range(0, columns * width).Select(_ => rng.NextSingle() - .5f).ToArray();
            var packed = new float[weights.Length + 1].AsSpan(1);
            PackedProjection.Pack(weights, packed, width, default);
            // Include every tail, a second tile and a third pass over the panel.
            for (int rows = 1; rows <= 47; rows++)
            {
                var input = Enumerable.Range(0, rows * width + 1).Select(_ => rng.NextSingle() - .5f).ToArray().AsSpan(1);
                var result = Enumerable.Repeat(-999f, rows * stride + 1).ToArray().AsSpan(1);
                PackedProjection.Project(packed, input, result, rows, width, stride, default, cpu);
                var narrow = Enumerable.Repeat(-999f, rows * stride).ToArray();
                PackedProjection.Project(packed, input, narrow, rows, width, stride, default, avx2);
                for (int r = 0; r < rows; r++)
                for (int j = 0; j < stride; j++)
                {
                    float sum = j >= columns ? -999f : 0;
                    if (j < columns)
                        for (int k = 0; k < width; k++)
                            sum = MathF.FusedMultiplyAdd(weights[j * width + k], input[r * width + k], sum);
                    int expected = BitConverter.SingleToInt32Bits(sum);
                    if (expected != BitConverter.SingleToInt32Bits(result[r * stride + j]) ||
                        expected != BitConverter.SingleToInt32Bits(narrow[r * stride + j]))
                        throw new InvalidDataException($"Projection mismatch at width={width}, rows={rows}, row={r}, column={j}.");
                    compared++;
                }
            }
            try { PackedProjection.Project(packed, new float[2 * width], new float[2 * stride],
                2, width, stride, new(true)); throw new InvalidDataException("Ignored projection cancellation."); }
            catch (OperationCanceledException) { }
            try { PackedProjection.Pack(weights, packed, width, new(true)); throw new InvalidDataException("Ignored cancellation."); }
            catch (OperationCanceledException) { }
        }
        var x = Enumerable.Range(0, 65536).Select(i => (i - 32768) * 12f / 32768).ToArray();
        var baseline = new float[x.Length]; var actual = new float[x.Length];
        TransformerKernels.GeluErf(x, baseline);
        BertFloatMath.Gelu(x, actual, default);
        float gelu = actual.Zip(baseline, (a, b) => Math.Abs(a - b)).Max();
        float exp = 0;
        for (int i = 0; i < x.Length; i += 8)
        {
            var values = -Vector256.Abs(Vector256.Create(x.AsSpan(i, 8))) * 8f;
            var vector = BertFloatMath.ExpNegative(values);
            for (int j = 0; j < 8; j++) exp = Math.Max(exp, Math.Abs(MathF.Exp(values[j]) - vector[j]));
        }
        if (!(gelu <= 1e-6 && exp <= 2e-7)) throw new InvalidDataException($"GELU {gelu} or exp {exp} exceeds error budget.");
        Console.WriteLine($"PASS compared={compared} maxAbsGelu={gelu:E6} maxAbsExp={exp:E6}");
    }
}
