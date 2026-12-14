using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding;

internal static class BertAttention
{
    // K is a private head-major copy, discarded after this layer. Keep the
    // final CLS-only query on the dense path since packing would not amortize.
    internal static void Run(CpuKernelDispatch cpu, JevHeadWork? work, ReadOnlySpan<float> q,
        Span<float> k, ReadOnlySpan<float> v, Span<float> output, Span<float> scores,
        int heads, int queries, int keys, int width, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || queries < 16 || width is not (32 or 64))
        {
            DenseHeadAttention.Run(cpu, q, k, v, output, scores, heads, queries, keys,
                width, false, (float)(1 / Math.Sqrt(width)), ct);
            return;
        }
        DenseHeadAttention.RequireFinite(q, ct);
        DenseHeadAttention.RequireFinite(k, ct);
        DenseHeadAttention.RequireFinite(v, ct);
        JevHeadAttention.Pack(k, keys, ct, width);
        if (work?.TryAttention(q, k, v, output, queries, keys, ct) == true) return;
        JevHeadWork.Attention(cpu, new(heads, heads, width, false), q, k, v, output, scores,
            queries, keys, 0, heads, true, ct);
    }
}
