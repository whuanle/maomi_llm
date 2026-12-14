using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models;

// Compiled into the model packages that use unpadded, head-major attention.
// Keep the scalar oracle's double dot and rounded F32 exponentials.
internal static class DenseHeadAttention
{
    internal static void Run(CpuKernelDispatch cpu, ReadOnlySpan<float> query, ReadOnlySpan<float> key,
        ReadOnlySpan<float> value, Span<float> output, Span<float> scores, int heads, int queries,
        int keys, int width, bool causal, float scale, CancellationToken ct, int queryPositionOffset = 0)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || width is not (32 or 64 or 128)
            || keys is < 1 or > 1024 || queries < 1 || heads < 1 || !float.IsFinite(scale)
            || (uint)queryPositionOffset > (uint)keys
            || query.Length != (long)heads * width * queries || key.Length != (long)heads * width * keys
            || value.Length != key.Length || output.Length != query.Length || scores.Length < keys
            || output.Overlaps(scores) || query.Overlaps(output) || key.Overlaps(output) || value.Overlaps(output)
            || query.Overlaps(scores) || key.Overlaps(scores) || value.Overlaps(scores))
        {
            TransformerKernels.Attention(query, key, value, default, output, scores,
                heads, queries, keys, width, queryPositionOffset, causal, scale, ct);
            return;
        }

        RequireFinite(query, ct);
        RequireFinite(key, ct);
        RequireFinite(value, ct);
        Span<double> logits = stackalloc double[keys];
        Span<double> sum = stackalloc double[width];
        for (int head = 0; head < heads; head++)
        {
            var k = key.Slice(head * keys * width, keys * width);
            var v = value.Slice(head * keys * width, keys * width);
            for (int i = 0; i < queries; i++)
            {
                ct.ThrowIfCancellationRequested();
                int offset = (head * queries + i) * width;
                int count = causal ? Math.Min(queryPositionOffset + i + 1, keys) : keys;
                var q = query.Slice(offset, width);
                double max = double.NegativeInfinity;
                int j = 0;
                // Interleave four independent keys, preserving each dot's order.
                for (; j <= count - 4; j += 4)
                {
                    if ((j & 63) == 0) ct.ThrowIfCancellationRequested();
                    var block = k.Slice(j * width, 4 * width);
                    double a = 0, b = 0, c = 0, d = 0;
                    for (int p = 0; p < width; p++)
                    {
                        double x = q[p];
                        a += x * block[p];
                        b += x * block[width + p];
                        c += x * block[2 * width + p];
                        d += x * block[3 * width + p];
                    }
                    max = Math.Max(max, logits[j] = a * scale);
                    max = Math.Max(max, logits[j + 1] = b * scale);
                    max = Math.Max(max, logits[j + 2] = c * scale);
                    max = Math.Max(max, logits[j + 3] = d * scale);
                }
                for (; j < count; j++)
                {
                    var row = k.Slice(j * width, width);
                    double dot = 0;
                    for (int p = 0; p < width; p++) dot += q[p] * (double)row[p];
                    max = Math.Max(max, logits[j] = dot * scale);
                }

                double denominator = 0;
                sum.Clear();
                for (j = 0; j < count; j++)
                {
                    if ((j & 63) == 0) ct.ThrowIfCancellationRequested();
                    float e = (float)Math.Exp(logits[j] - max);
                    scores[j] = e;
                    denominator += e;
                    var weight = Vector256.Create((double)e);
                    var row = v.Slice(j * width, width);
                    for (int p = 0; p < width; p += 4)
                    {
                        var values = Avx.ConvertToVector256Double(Vector128.Create(row.Slice(p, 4)));
                        (Vector256.Create(sum.Slice(p, 4)) + values * weight).CopyTo(sum[p..]);
                    }
                }
                scores[count..keys].Clear();
                for (int p = 0; p < width; p++) output[offset + p] = (float)(sum[p] / denominator);
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    internal static void RequireFinite(ReadOnlySpan<float> values, CancellationToken ct)
    {
        // Matched heads are multiples of 32, so every load is a full vector.
        for (int i = 0; i < values.Length; i += 8)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            if (!Vector256.LessThanOrEqualAll(Vector256.Abs(Vector256.Create(values.Slice(i, 8))),
                    Vector256.Create(float.MaxValue)))
                throw new ArgumentException("Kernel input must contain only finite values.");
        }
    }
}
