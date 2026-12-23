#if NET9_0_OR_GREATER
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

internal static class ForegroundTests
{
    internal static void Check()
    {
        var cpu = CpuKernelDispatch.Prepare(new() { AllowFp32Accumulation = true });
        if (!cpu.UsesFp32Fma) return;
        var random = new Random(320);
        float[] input = new float[128*128+1], original = new float[128*128], result = new float[original.Length];
        var values = input.AsSpan(1);
        for (int i=0; i<values.Length; i++) values[i] = random.NextSingle()*32-28;
        values[..8].Fill(-1.5f);
        float tie = -MathF.Log(4);
        new[] { float.NaN, float.NegativeInfinity, float.PositiveInfinity, tie,
            float.BitIncrement(tie), float.BitDecrement(tie), -1.499f, 0f }.CopyTo(values[8..]);
        cpu.Sigmoid(values, original);
        ForegroundSigmoid.Run(values, result, default);
        for (int i=0; i<values.Length; i++)
        {
            if ((original[i] > .2f) != (result[i] > .2f) || original[i] > .2f && original[i] != result[i])
                throw new InvalidDataException($"Foreground mismatch {i}.");
        }
        try
        {
            ForegroundSigmoid.Run(values, result, new CancellationToken(true));
            throw new InvalidOperationException("Detector ignored cancellation.");
        }
        catch (OperationCanceledException) { }
    }
}
#endif
