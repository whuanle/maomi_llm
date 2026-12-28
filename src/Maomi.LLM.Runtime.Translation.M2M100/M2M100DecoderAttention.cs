using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using static Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100Profile;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

internal static class M2M100DecoderAttention
{
    // One unpadded query per head. Keys and values retain their head-major
    // layout, including the mirror gathered from partially filled KV blocks.
    internal static void Run(CpuKernelDispatch cpu, ReadOnlySpan<float> query, ReadOnlySpan<float> key,
        ReadOnlySpan<float> value, Span<float> output, Span<float> scores, int keys, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || keys is < 4 or > MaximumSourceTokens ||
            query.Length != HiddenSize || output.Length != HiddenSize || key.Length != keys * HiddenSize ||
            value.Length != key.Length || scores.Length < keys || output.Overlaps(scores) ||
            query.Overlaps(output) || key.Overlaps(output) || value.Overlaps(output) ||
            query.Overlaps(scores) || key.Overlaps(scores) || value.Overlaps(scores))
        {
            DenseHeadAttention.Run(cpu, query, key, value, output, scores, AttentionHeads, 1, keys,
                HeadWidth, false, .125f, ct);
            return;
        }

        DenseHeadAttention.RequireFinite(query, ct);
        DenseHeadAttention.RequireFinite(key, ct);
        DenseHeadAttention.RequireFinite(value, ct);
        Span<double> logits = stackalloc double[keys];
        Span<double> sum = stackalloc double[HeadWidth];
        Span<double> q = stackalloc double[HeadWidth];
        for (int head = 0; head < AttentionHeads; head++)
        {
            ct.ThrowIfCancellationRequested();
            int offset = head * HeadWidth;
            var source = query.Slice(offset, HeadWidth);
            for (int p = 0; p < HeadWidth; p++) q[p] = source[p];
            var k = key.Slice(offset * keys, keys * HeadWidth);
            var v = value.Slice(offset * keys, keys * HeadWidth);
            int j = 0;
            var maxima = Vector256.Create(double.NegativeInfinity);
            for (; j <= keys - 4; j += 4)
            {
                if ((j & 63) == 0) ct.ThrowIfCancellationRequested();
                var dots = DotFour(q, k.Slice(j * HeadWidth, 4 * HeadWidth)) * .125;
                dots.StoreUnsafe(ref logits[j]);
                maxima = Avx.Max(maxima, dots);
            }
            double max = Math.Max(Math.Max(maxima[0], maxima[1]), Math.Max(maxima[2], maxima[3]));
            for (; j < keys; j++)
            {
                var row = k.Slice(j * HeadWidth, HeadWidth);
                double dot = 0;
                for (int p = 0; p < HeadWidth; p++) dot += q[p] * row[p];
                max = Math.Max(max, logits[j] = dot * .125);
            }

            double denominator = 0;
            sum.Clear();
            for (j = 0; j < keys; j++)
            {
                if ((j & 63) == 0) ct.ThrowIfCancellationRequested();
                float e = (float)Math.Exp(logits[j] - max);
                scores[j] = e;
                denominator += e;
                var weight = Vector256.Create((double)e);
                ref float row = ref MemoryMarshal.GetReference(v[(j * HeadWidth)..]);
                for (nuint p = 0; p < HeadWidth; p += 4)
                {
                    var values = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref row, p));
                    var previous = Vector256.LoadUnsafe(ref sum[0], p);
                    (previous + values * weight).StoreUnsafe(ref sum[0], p);
                }
            }
            var divisor = Vector256.Create(denominator);
            var result = output.Slice(offset, HeadWidth);
            for (int p = 0; p < HeadWidth; p += 4)
                Avx.ConvertToVector128Single(Vector256.LoadUnsafe(ref sum[p]) / divisor).StoreUnsafe(ref result[p]);
        }
        ct.ThrowIfCancellationRequested();
    }

    // Transpose four channels at a time. Each double lane accumulates one
    // whole dot from channel 0 to 63, without a horizontal reduction.
    private static Vector256<double> DotFour(ReadOnlySpan<double> q, ReadOnlySpan<float> keys)
    {
        ref float first = ref MemoryMarshal.GetReference(keys);
        var sum = Vector256<double>.Zero;
        for (int p = 0; p < HeadWidth; p += 4)
        {
            var a = Vector128.LoadUnsafe(ref first, (nuint)p);
            var b = Vector128.LoadUnsafe(ref first, (nuint)(p + HeadWidth));
            var c = Vector128.LoadUnsafe(ref first, (nuint)(p + 2 * HeadWidth));
            var d = Vector128.LoadUnsafe(ref first, (nuint)(p + 3 * HeadWidth));
            var abLow = Sse.UnpackLow(a, b);
            var abHigh = Sse.UnpackHigh(a, b);
            var cdLow = Sse.UnpackLow(c, d);
            var cdHigh = Sse.UnpackHigh(c, d);
            sum += Avx.ConvertToVector256Double(Sse.Shuffle(abLow, cdLow, 0x44)) * q[p];
            sum += Avx.ConvertToVector256Double(Sse.Shuffle(abLow, cdLow, 0xee)) * q[p + 1];
            sum += Avx.ConvertToVector256Double(Sse.Shuffle(abHigh, cdHigh, 0x44)) * q[p + 2];
            sum += Avx.ConvertToVector256Double(Sse.Shuffle(abHigh, cdHigh, 0xee)) * q[p + 3];
        }
        return sum;
    }
}
