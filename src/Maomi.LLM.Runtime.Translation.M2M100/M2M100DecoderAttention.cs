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
        Compute(query, key, value, output, scores, keys, ct, null, 0);
    }

    // The caller holds the row lock through the entire read. The mirror is
    // token-major within each block, including the last uncommitted token.
    internal static void RunSelf(DecoderBatch.Row row, int layer, ReadOnlySpan<float> query,
        ReadOnlySpan<float> currentKey, ReadOnlySpan<float> currentValue,
        Span<float> output, Span<float> scores, CancellationToken ct)
    {
        int keys = row.Position + 1;
        if (query.Length != HiddenSize || currentKey.Length != HiddenSize || currentValue.Length != HiddenSize ||
            output.Length != HiddenSize || scores.Length < keys || query.Overlaps(output) ||
            query.Overlaps(scores) || output.Overlaps(scores))
            throw new ArgumentException("Invalid decoder self-attention buffers.");
        ct.ThrowIfCancellationRequested();
        currentKey.CopyTo(row.Self(layer, 0, row.Position, 1));
        currentValue.CopyTo(row.Self(layer, 1, row.Position, 1));
        DenseHeadAttention.RequireFinite(query, ct);
        for (int start = 0; start < keys; start += DecoderBatch.BlockTokens)
        {
            int count = Math.Min(DecoderBatch.BlockTokens, keys - start);
            DenseHeadAttention.RequireFinite(row.Self(layer, 0, start, count), ct);
            DenseHeadAttention.RequireFinite(row.Self(layer, 1, start, count), ct);
        }
        Compute(query, default, default, output, scores, keys, ct, row, layer);
    }

    private static void Compute(ReadOnlySpan<float> query, ReadOnlySpan<float> key, ReadOnlySpan<float> value,
        Span<float> output, Span<float> scores, int keys, CancellationToken ct, DecoderBatch.Row? mirror, int layer)
    {
        int blockSize = mirror is null ? keys : DecoderBatch.BlockTokens;
        int stride = mirror is null ? HeadWidth : HiddenSize;
        Span<double> logits = stackalloc double[keys];
        Span<double> sum = stackalloc double[HeadWidth];
        Span<double> q = stackalloc double[HeadWidth];
        for (int head = 0; head < AttentionHeads; head++)
        {
            ct.ThrowIfCancellationRequested();
            int offset = head * HeadWidth;
            var source = query.Slice(offset, HeadWidth);
            for (int p = 0; p < HeadWidth; p++) q[p] = source[p];
            var maxima = Vector256.Create(double.NegativeInfinity);
            double max = double.NegativeInfinity;
            for (int start = 0; start < keys; start += blockSize)
            {
                int count = Math.Min(blockSize, keys - start);
                var k = mirror is null ? key.Slice(offset * keys, keys * HeadWidth)
                    : mirror.Self(layer, 0, start, count)[offset..];
                int j = 0;
                for (; j <= count - 4; j += 4)
                {
                    if (((start + j) & 63) == 0) ct.ThrowIfCancellationRequested();
                    var dots = DotFour(q, k.Slice(j * stride, 3 * stride + HeadWidth), stride) * .125;
                    dots.StoreUnsafe(ref logits[start + j]);
                    maxima = Avx.Max(maxima, dots);
                }
                for (; j < count; j++)
                {
                    var row = k.Slice(j * stride, HeadWidth);
                    double dot = 0;
                    for (int p = 0; p < HeadWidth; p++) dot += q[p] * row[p];
                    max = Math.Max(max, logits[start + j] = dot * .125);
                }
            }
            max = Math.Max(max, Math.Max(Math.Max(maxima[0], maxima[1]), Math.Max(maxima[2], maxima[3])));

            double denominator = 0;
            sum.Clear();
            for (int start = 0; start < keys; start += blockSize)
            {
                int count = Math.Min(blockSize, keys - start);
                var v = mirror is null ? value.Slice(offset * keys, keys * HeadWidth)
                    : mirror.Self(layer, 1, start, count)[offset..];
                for (int j = 0; j < count; j++)
                {
                    if (((start + j) & 63) == 0) ct.ThrowIfCancellationRequested();
                    float e = (float)Math.Exp(logits[start + j] - max);
                    scores[start + j] = e;
                    denominator += e;
                    var weight = Vector256.Create((double)e);
                    ref float row = ref MemoryMarshal.GetReference(v.Slice(j * stride, HeadWidth));
                    for (nuint p = 0; p < HeadWidth; p += 4)
                    {
                        var values = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref row, p));
                        var previous = Vector256.LoadUnsafe(ref sum[0], p);
                        (previous + values * weight).StoreUnsafe(ref sum[0], p);
                    }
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
    private static Vector256<double> DotFour(ReadOnlySpan<double> q, ReadOnlySpan<float> keys, int stride)
    {
        ref float first = ref MemoryMarshal.GetReference(keys);
        ref float second = ref MemoryMarshal.GetReference(keys[stride..]);
        ref float third = ref MemoryMarshal.GetReference(keys[(2 * stride)..]);
        ref float fourth = ref MemoryMarshal.GetReference(keys[(3 * stride)..]);
        var sum = Vector256<double>.Zero;
        for (int p = 0; p < HeadWidth; p += 4)
        {
            var a = Vector128.LoadUnsafe(ref first, (nuint)p);
            var b = Vector128.LoadUnsafe(ref second, (nuint)p);
            var c = Vector128.LoadUnsafe(ref third, (nuint)p);
            var d = Vector128.LoadUnsafe(ref fourth, (nuint)p);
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
