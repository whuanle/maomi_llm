using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

// AVX2 GQA. A group of four keys feeds four independent FP64 dots in
// dimension order. Keep the original softmax rounding and value order.
internal static class JevHeadAttention
{

    // Only reshape private head-major keys. Callers that cache prefixes
    // must finish transferring canonical post-RoPE K/V before packing.
    internal static void Pack(Span<float> keys, int total, CancellationToken ct, int width = 128)
    {
        if (width is not (32 or 64 or 128)) throw new ArgumentOutOfRangeException(nameof(width));
        int D = width;
        Span<float> tmp = stackalloc float[D * 4];
        if (total < 1 || total > 1024 || keys.Length % (total * D) != 0)
            throw new ArgumentException("Invalid Jev key storage.");
        for (int head = 0; head < keys.Length; head += total * D)
        for (int j = 0; j <= total - 4; j += 4)
        {
            ct.ThrowIfCancellationRequested();
            var block = keys.Slice(head + j * D, 4 * D);
            for (int p = 0; p < D; p += 4)
            {
                var a = Vector128.Create(block[p..]);
                var b = Vector128.Create(block[(p + D)..]);
                var c = Vector128.Create(block[(p + 2 * D)..]);
                var d = Vector128.Create(block[(p + 3 * D)..]);
                var ab = Sse.UnpackLow(a, b);
                var cd = Sse.UnpackLow(c, d);
                Sse.Shuffle(ab, cd, 0x44).CopyTo(tmp[(p * 4)..]);
                Sse.Shuffle(ab, cd, 0xee).CopyTo(tmp[(p * 4 + 4)..]);
                ab = Sse.UnpackHigh(a, b);
                cd = Sse.UnpackHigh(c, d);
                Sse.Shuffle(ab, cd, 0x44).CopyTo(tmp[(p * 4 + 8)..]);
                Sse.Shuffle(ab, cd, 0xee).CopyTo(tmp[(p * 4 + 12)..]);
            }
            tmp.CopyTo(block);
        }
    }

    internal static void Run(ReadOnlySpan<float> query, ReadOnlySpan<float> keys, ReadOnlySpan<float> values,
        Span<float> output, Span<float> scores, int queries, int total, CancellationToken ct,
        int width = 128, bool causal = true)
    {
        if (width is not (32 or 64 or 128)) throw new ArgumentOutOfRangeException(nameof(width));
        int D = width;
        if (total is < 1 or > 1024 || queries < 1 || queries > total ||
            query.Length != queries * D || keys.Length != total * D || values.Length != keys.Length ||
            output.Length != query.Length || scores.Length < total)
            throw new ArgumentException("Invalid Jev attention dimensions.");
        Span<double> logits = stackalloc double[total];
        ref float k = ref MemoryMarshal.GetReference(keys);
        ref float v = ref MemoryMarshal.GetReference(values);
        float scale = 1 / MathF.Sqrt(D);
        for (int i = 0; i < queries; i++)
        {
            ct.ThrowIfCancellationRequested();
            var q = query.Slice(i * D, D);
            int count = causal ? total - queries + i + 1 : total;
            // Packed groups may straddle the causal boundary. Only the first
            // count scores participate in the maximum, softmax and V sum.
            int end = Math.Min((count + 3) & ~3, total & ~3);
            int j = 0;
            for (; j <= end - 16; j += 16)
            {
                Vector256<double> a = default, b = default, c = default, d = default;
                ref float src = ref Unsafe.Add(ref k, j * D);
                for (int p = 0; p < D; p++)
                {
                    var x = Vector256.Create((double)q[p]);
                    a += x * Four(ref src, p * 4);
                    b += x * Four(ref src, p * 4 + D * 4);
                    c += x * Four(ref src, p * 4 + D * 8);
                    d += x * Four(ref src, p * 4 + D * 12);
                }
                (a * scale).CopyTo(logits[j..]);
                (b * scale).CopyTo(logits[(j + 4)..]);
                (c * scale).CopyTo(logits[(j + 8)..]);
                (d * scale).CopyTo(logits[(j + 12)..]);
            }
            for (; j < end; j += 4)
            {
                Vector256<double> dot = default;
                for (int p = 0; p < D; p++) dot += Four(ref k, j * D + p * 4) * (double)q[p];
                (dot * scale).CopyTo(logits[j..]);
            }
            // The last incomplete group of the head stays row-major.
            for (; j < count; j++)
            {
                var row = keys.Slice(j * D, D);
                double dot = 0;
                for (int p = 0; p < D; p++) dot += q[p] * (double)row[p];
                logits[j] = dot * scale;
            }
            double max = double.NegativeInfinity, denominator = 0;
            for (j = 0; j < count; j++) max = Math.Max(max, logits[j]);
            for (j = 0; j < count; j++)
            {
                scores[j] = (float)Math.Exp(logits[j] - max);
                denominator += scores[j];
            }
            var dst = output.Slice(i * D, D);
            for (int p = 0; p < D; p += 16)
            {
                Vector256<double> a = default, b = default, c = default, d = default;
                for (j = 0; j < count; j++)
                {
                    var weight = Vector256.Create((double)scores[j]);
                    int pos = j * D + p;
                    a += Four(ref v, pos) * weight;
                    b += Four(ref v, pos + 4) * weight;
                    c += Four(ref v, pos + 8) * weight;
                    d += Four(ref v, pos + 12) * weight;
                }
                Avx.ConvertToVector128Single(a / denominator).CopyTo(dst[p..]);
                Avx.ConvertToVector128Single(b / denominator).CopyTo(dst[(p + 4)..]);
                Avx.ConvertToVector128Single(c / denominator).CopyTo(dst[(p + 8)..]);
                Avx.ConvertToVector128Single(d / denominator).CopyTo(dst[(p + 12)..]);
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> Four(ref float data, int offset) =>
        Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref data, (nuint)offset));
}
