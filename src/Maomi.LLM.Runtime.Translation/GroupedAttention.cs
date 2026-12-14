using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Translation;

// Four adjacent queries share the same KV head. Keep the persistent cache
// token-major and transpose only the current four queries into FP64 lanes.
internal static class GroupedAttention
{
    internal static bool TryRun(CpuKernelDispatch cpu, ReadOnlySpan<float> query,
        ReadOnlySpan<float> keys, ReadOnlySpan<float> values, Span<float> output, Span<float> scores,
        int rows, int past, int kvHeads, bool index, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || past + rows < 8) return false;
        int width = index ? 256 : 128;
        int heads = 2048 / width, stride = kvHeads * width;
        if (rows < 1 || past < 0 || (long)past + rows > 671 || scores.Length < past + rows ||
            query.Length != rows * 2048 || output.Length != query.Length ||
            (index ? kvHeads != 2 : kvHeads is not (1 or 4)) ||
            keys.Length < (past + rows) * stride || values.Length < (past + rows) * stride)
            throw new ArgumentException("Invalid grouped attention layout.");

        float scale = 1f / MathF.Sqrt(width);
        Span<Vector128<float>> logits = stackalloc Vector128<float>[past + rows];
        for (int row = 0; row < rows; row++)
        for (int head = 0; head < heads; head += 4)
        {
            ct.ThrowIfCancellationRequested();
            int visible = past + row + 1, kv = head / (heads / kvHeads) * width;
            int start = row * 2048 + head * width;
            Dots(query.Slice(start, 4 * width), keys[kv..], stride, logits[..visible], width, scale, index);
            for (int lane = 0; lane < 4; lane++)
            {
                var weights = scores[..visible];
                double denominator = 0;
                if (index)
                {
                    // IndexTranslate rounds the dot before scaling and the
                    // normalized weights before the V product.
                    float max = float.NegativeInfinity;
                    for (int t = 0; t < visible; t++) max = MathF.Max(max, logits[t][lane]);
                    for (int t = 0; t < visible; t++) denominator += weights[t] = MathF.Exp(logits[t][lane] - max);
                    for (int t = 0; t < visible; t++) weights[t] = (float)(weights[t] / denominator);
                    denominator = 1;
                }
                else
                {
                    double max = double.NegativeInfinity;
                    for (int t = 0; t < visible; t++) max = Math.Max(max, logits[t][lane]);
                    for (int t = 0; t < visible; t++) denominator += weights[t] = (float)Math.Exp(logits[t][lane] - max);
                }
                HeadValues.Reduce(cpu, values[kv..], stride, weights, denominator,
                    output.Slice(start + lane * width, width), ct);
            }
        }
        return true;
    }

    private static void Dots(ReadOnlySpan<float> query, ReadOnlySpan<float> keys, int stride,
        Span<Vector128<float>> logits, int width, float scale, bool index)
    {
        Span<Vector256<double>> q = stackalloc Vector256<double>[width];
        for (int d = 0; d < width; d++)
            q[d] = Avx.ConvertToVector256Double(Vector128.Create(query[d], query[width + d],
                query[2 * width + d], query[3 * width + d]));

        // Interleave four tokens. Every lane accumulates in dimension order.
        int t = 0;
        for (; t <= logits.Length - 4; t += 4)
        {
            var k = keys.Slice(t * stride, 3 * stride + width);
            Vector256<double> a = default, b = default, c = default, e = default;
            for (int d = 0; d < width; d++)
            {
                var x = q[d];
                a += x * (double)k[d];
                b += x * (double)k[stride + d];
                c += x * (double)k[2 * stride + d];
                e += x * (double)k[3 * stride + d];
            }
            logits[t] = Scale(a);
            logits[t + 1] = Scale(b);
            logits[t + 2] = Scale(c);
            logits[t + 3] = Scale(e);
        }
        for (; t < logits.Length; t++)
        {
            var k = keys.Slice(t * stride, width);
            Vector256<double> sum = default;
            for (int d = 0; d < width; d++) sum += q[d] * (double)k[d];
            logits[t] = Scale(sum);
        }

        Vector128<float> Scale(Vector256<double> dot) => index
            ? Avx.ConvertToVector128Single(dot) * scale
            : Avx.ConvertToVector128Single(dot * (double)scale);
    }
}
