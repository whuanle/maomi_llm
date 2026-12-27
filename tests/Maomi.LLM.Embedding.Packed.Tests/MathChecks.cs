using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Models.Embedding;

internal static class MathChecks
{
    internal static void Run()
    {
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
        {
            const int columns = 32, stride = 37;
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
