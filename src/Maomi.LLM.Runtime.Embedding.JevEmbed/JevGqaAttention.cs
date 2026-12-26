using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

// The two frozen GQA profiles share each rotated key and value across
// multiple query heads. Transpose each KV head exactly once per layer.
internal sealed class JevGqaAttention(CpuScheduler scheduler, JevHeads shape)
    : SpareCpuWork(scheduler, Math.Min(4, scheduler.MaxConcurrency))
{
    private nint _q, _k, _v, _output;
    private int _next, _keys, _queries;
    private CancellationToken _token;

    internal void Run(ReadOnlySpan<float> q, ReadOnlySpan<float> rotatedK, ReadOnlySpan<float> nativeV,
        Span<float> k, Span<float> v, Span<float> output, int queries, int keys, CancellationToken ct)
    {
        int width = shape.Width, stride = shape.KvCount * width;
        if (keys is < 1 or > JevEmbedSpec.MaxTokens || queries < 1 || queries > keys || width is not (64 or 128) ||
            shape.Count is < 1 or > 16 || shape.KvCount < 1 || shape.Count % shape.KvCount != 0 ||
            q.Length != shape.Count * queries * width || output.Length != q.Length ||
            rotatedK.Length != stride * keys || nativeV.Length != rotatedK.Length ||
            k.Length != rotatedK.Length || v.Length != k.Length || k.Overlaps(rotatedK) || v.Overlaps(nativeV) ||
            k.Overlaps(q) || k.Overlaps(nativeV) || k.Overlaps(v) || v.Overlaps(q) || v.Overlaps(rotatedK) ||
            q.Overlaps(output) || k.Overlaps(output) || v.Overlaps(output))
            throw new ArgumentException("Invalid JevEmbed GQA buffers.");
        ct.ThrowIfCancellationRequested();
        DenseHeadAttention.RequireFinite(q, ct);
        DenseHeadAttention.RequireFinite(rotatedK, ct);
        DenseHeadAttention.RequireFinite(nativeV, ct);
        int full = keys & ~15;
        for (int head = 0; head < shape.KvCount; head++)
        {
            int offset = head * keys * width, n = full * width;
            if (n > 0) PackedProjection.Pack(rotatedK.Slice(offset, n), k.Slice(offset, n), width, ct);
            rotatedK.Slice(offset + n, (keys - full) * width).CopyTo(k[(offset + n)..]);
            for (int t = 0; t < keys; t++)
            {
                if ((t & 63) == 0) ct.ThrowIfCancellationRequested();
                int pos = t * stride + head * width;
                for (int d = 0; d < width; d += 16)
                    nativeV.Slice(pos + d, 16).CopyTo(v.Slice(offset + d * keys + t * 16, 16));
            }
        }
        if (queries >= 32 && TryParallel(q, k, v, output, queries, keys, ct)) return;
        for (int i = 0; i < shape.Count; i++) Head(q, k, v, output, i, queries, keys, ct);
    }

    private void Head(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        Span<float> output, int head, int queries, int keys, CancellationToken ct)
    {
        int width = shape.Width, kv = head / (shape.Count / shape.KvCount);
        k = k.Slice(kv * keys * width, keys * width);
        v = v.Slice(kv * keys * width, keys * width);
        int full = keys & ~15, pitch = (keys + 15) & ~15;
        Span<float> last = stackalloc float[full == keys ? 0 : 16 * width];
        if (!last.IsEmpty)
        {
            last.Clear();
            for (int i = full; i < keys; i++)
                for (int d = 0; d < width; d++) last[d * 16 + (i - full)] = k[i * width + d];
        }
        Span<float> scores = stackalloc float[6 * pitch];
        float scale = 1f / MathF.Sqrt(width);
        for (int j = 0; j < queries; j += 6)
        {
            ct.ThrowIfCancellationRequested();
            int count = Math.Min(6, queries - j), start = (head * queries + j) * width;
            var input = q.Slice(start, count * width);
            // Restrict both GEMMs to the longest visible prefix in the
            // tile. The final single-row Qwen3 query uses absolute key N-1.
            int visible = shape.Causal ? keys - queries + j + count : keys;
            int padded = (visible + 15) & ~15;
            int complete = Math.Min(full, padded);
            if (complete > 0)
                PackedProjection.Project(k[..(complete * width)], input, scores, count, width, padded, ct);
            if (visible > full)
                PackedProjection.Project(last, input, scores[full..], count, width, padded, ct);
            for (int i = 0; i < count; i++)
            {
                var row = scores.Slice(i * padded, padded);
                int limit = shape.Causal ? visible - count + i + 1 : visible;
                row[limit..].Fill(float.NegativeInfinity);
                Normalize(row, scale);
                if (visible != padded) row[..visible].CopyTo(scores.Slice(i * visible, visible));
            }
            var probs = scores[..(count * visible)];
            var result = output.Slice(start, count * width);
            if (visible == keys)
                PackedProjection.Project(v, probs, result, count, visible, width, ct);
            else
                for (int d = 0; d < width; d += 16)
                    PackedProjection.Project(v.Slice(d * keys, visible * 16), probs,
                        result[d..], count, visible, width, ct);
        }
    }

    private static void Normalize(Span<float> row, float scale)
    {
        var max = Vector256.Create(float.NegativeInfinity);
        for (int i = 0; i < row.Length; i += 8)
        {
            var logits = Vector256.Create(row.Slice(i, 8));
            if (!Vector256.EqualsAll(logits, logits)) throw new ArithmeticException("Invalid attention logit.");
            max = Avx.Max(max, logits);
        }
        var m = Avx.Max(max.GetLower(), max.GetUpper());
        m = Sse.Max(m, Sse.Shuffle(m, m, 0x4e));
        var peak = Vector256.Create(Sse.Max(m, Sse.Shuffle(m, m, 0xb1)).ToScalar());
        if (!float.IsFinite(peak.ToScalar())) throw new ArithmeticException("Non-finite attention logit.");
        Vector256<float> sum = default;
        for (int i = 0; i < row.Length; i += 8)
        {
            var p = BertFloatMath.ExpNegative((Vector256.Create(row.Slice(i, 8)) - peak) * scale);
            p.CopyTo(row[i..]);
            sum += p;
        }
        float inverse = 1 / Vector256.Sum(sum);
        for (int i = 0; i < row.Length; i += 8)
            (Vector256.Create(row.Slice(i, 8)) * inverse).CopyTo(row[i..]);
    }

    private unsafe bool TryParallel(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        Span<float> output, int queries, int keys, CancellationToken ct)
    {
        int workers = AvailableWorkers;
        if (workers <= 1) return false;
        Enter();
        fixed (float* qp = q, kp = k, vp = v, op = output)
        {
            _q = (nint)qp; _k = (nint)kp; _v = (nint)vp; _output = (nint)op;
            _queries = queries; _keys = keys; _token = ct;
            _next = 0;
            try { RunWorkers(workers); }
            finally
            {
                _q = _k = _v = _output = 0;
                _token = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }

    protected override unsafe void Drain()
    {
        while (!Failed)
        {
            int head = Interlocked.Increment(ref _next) - 1;
            if (head >= shape.Count) return;
            int qLen = _queries * shape.Count * shape.Width, kvLen = _keys * shape.KvCount * shape.Width;
            Head(new((void*)_q, qLen), new((void*)_k, kvLen), new((void*)_v, kvLen),
                new((void*)_output, qLen), head, _queries, _keys, _token);
        }
    }
}
