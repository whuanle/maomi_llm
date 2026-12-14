using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Translation;

internal static class TranslationActivations
{
    internal static void RequireFinite(CpuKernelDispatch cpu, ReadOnlySpan<float> values,
        string message, CancellationToken ct)
    {
        int i = 0;
        if (cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
        {
            // An all-ones exponent catches both infinities and every NaN payload.
            var mask = Vector256.Create(0x7f800000);
            for (; i <= values.Length - 8; i += 8)
            {
                if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
                var bits = Vector256.Create(values[i..]).AsInt32();
                if (Vector256.EqualsAny(bits & mask, mask)) throw new ArithmeticException(message);
            }
        }
        for (; i < values.Length; i++)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            if (!float.IsFinite(values[i])) throw new ArithmeticException(message);
        }
    }

    // Each model computes its own inverse RMS with the original F64 summation order.
    internal static void Scale(CpuKernelDispatch cpu, ReadOnlySpan<float> x, float inverse,
        ReadOnlySpan<float> gamma, Span<float> y)
    {
        int d = 0;
        if (cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
        {
            for (; d <= x.Length - 8; d += 8)
            {
                var value = Vector256.Create(x[d..]) * inverse;
                (value * Vector256.Create(gamma[d..])).CopyTo(y[d..]);
            }
        }
        for (; d < x.Length; d++) y[d] = (x[d] * inverse) * gamma[d];
    }
}
