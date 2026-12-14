using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Translation;

// Token-major KV. Each family computes its own visibility, rounding and denominator.
internal static class HeadValues
{
    internal static void Reduce(CpuKernelDispatch cpu, ReadOnlySpan<float> values, int stride,
        ReadOnlySpan<float> weights, double denominator, Span<float> target, CancellationToken ct)
    {
        if (weights.IsEmpty || stride < target.Length ||
            (long)(weights.Length - 1) * stride + target.Length > values.Length ||
            values.Overlaps(target) || weights.Overlaps(target))
            throw new ArgumentException("Invalid attention value layout.");
        ct.ThrowIfCancellationRequested();
        int d = 0;
        if (cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
        {
            for (; d <= target.Length - 16; d += 16)
            {
                ct.ThrowIfCancellationRequested();
                Vector256<double> a = default, b = default, c = default, e = default;
                for (int t = 0; t < weights.Length; t++)
                {
                    var factor = Vector256.Create((double)weights[t]);
                    var block = values.Slice(t * stride + d, 16);
                    a += factor * Avx.ConvertToVector256Double(Vector128.Create(block));
                    b += factor * Avx.ConvertToVector256Double(Vector128.Create(block[4..]));
                    c += factor * Avx.ConvertToVector256Double(Vector128.Create(block[8..]));
                    e += factor * Avx.ConvertToVector256Double(Vector128.Create(block[12..]));
                }
                Avx.ConvertToVector128Single(a / denominator).CopyTo(target[d..]);
                Avx.ConvertToVector128Single(b / denominator).CopyTo(target[(d + 4)..]);
                Avx.ConvertToVector128Single(c / denominator).CopyTo(target[(d + 8)..]);
                Avx.ConvertToVector128Single(e / denominator).CopyTo(target[(d + 12)..]);
            }
        }
        for (; d < target.Length; d++)
        {
            double sum = 0;
            for (int t = 0; t < weights.Length; t++) sum += (double)weights[t] * values[t * stride + d];
            target[d] = (float)(sum / denominator);
        }
    }
}
