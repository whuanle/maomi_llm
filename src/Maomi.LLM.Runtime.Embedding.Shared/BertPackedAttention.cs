using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding;

// FP32 bidirectional attention. All temporaries are head-local: a partial
// 16-key panel and at most six rows of logits. The full N*N matrix never
// escapes into the workspace. Q, K and V contain one unpadded sentence.
internal sealed class BertPackedAttention(CpuScheduler scheduler, int threads,
    Func<IThreadPoolWorkItem, bool>? queue, bool shortJoin = false)
    : SpareCpuWork(scheduler, threads, queue, shortJoin)
{
    private nint _q, _k, _v, _output;
    private int _next, _heads, _keys, _queries, _width;
    private CancellationToken _token;
    private float[]? _relativeBias;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Run(BertPackedAttention? work, ReadOnlySpan<float> q,
        ReadOnlySpan<float> nativeK, ReadOnlySpan<float> nativeV, Span<float> k, Span<float> v,
        Span<float> output, int heads, int queries, int keys, int width, CancellationToken ct, float[]? relativeBias = null)
    {
        if (keys is < 1 or > 512 || queries < 1 || queries > keys || width is not (32 or 64) ||
            heads is < 1 or > 16 || q.Length != heads * queries * width || output.Length != q.Length ||
            (relativeBias != null && (relativeBias.Length % heads != 0 ||
                (relativeBias.Length / heads & 1) == 0 || relativeBias.Length / heads < 2 * keys - 1)) ||
            nativeK.Length != heads * keys * width || nativeV.Length != nativeK.Length ||
            k.Length != nativeK.Length || v.Length != k.Length ||
            q.Overlaps(output) || k.Overlaps(output) || v.Overlaps(output))
            throw new ArgumentException("Invalid BERT attention buffers.");
        ct.ThrowIfCancellationRequested();
        Pack(nativeK, nativeV, k, v, heads, keys, width, ct);
        if (queries >= 10 && work?.TryParallel(q, k, v, output, heads, queries, keys, width, ct, relativeBias) == true) return;
        for (int i = 0; i < heads; i++) Head(q, k, v, output, i, heads, queries, keys, width, ct, relativeBias);
    }

    internal static void Pack(ReadOnlySpan<float> nativeK, ReadOnlySpan<float> nativeV,
        Span<float> k, Span<float> v, int heads, int keys, int width, CancellationToken ct)
    {
        // K panels are transposed [key / 16, dimension, key % 16].
        // Keep the final partial panel as ordinary key rows until execution.
        // Split V directly into [dimension / 16, key, dimension % 16].
        int stride = heads * width;
        int full = keys & ~15;
        for (int head = 0; head < heads; head++)
        {
            ct.ThrowIfCancellationRequested();
            int offset = head * keys * width;
            for (int t = 0; t < full; t += 16)
            {
                int pos = t * stride + head * width;
                for (int d = 0; d < width; d += 8)
                {
                    var target = k[(offset + t * width + d * 16)..];
                    PackedProjection.Transpose(nativeK[(pos + d)..], stride, target);
                    PackedProjection.Transpose(nativeK[(pos + 8 * stride + d)..], stride, target[8..]);
                }
            }
            for (int t = 0; t < keys; t++)
            {
                int pos = t * stride + head * width;
                if (t >= full) nativeK.Slice(pos, width).CopyTo(k.Slice(offset + t * width, width));
                for (int d = 0; d < width; d += 16)
                    nativeV.Slice(pos + d, 16).CopyTo(v.Slice(offset + d * keys + t * 16, 16));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Head(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        Span<float> output, int head, int heads, int queries, int keys, int width, CancellationToken ct, float[]? relativeBias)
    {
        k = k.Slice(head * keys * width, keys * width);
        v = v.Slice(head * keys * width, keys * width);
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
        int biasStride = relativeBias == null ? 0 : relativeBias.Length / heads;
        int centre = head * biasStride + biasStride / 2;
        for (int j = 0; j < queries; j += 6)
        {
            int count = Math.Min(6, queries - j), start = (head * queries + j) * width;
            var input = q.Slice(start, count * width);
            if (full > 0)
                PackedProjection.Project(k[..(full * width)], input, scores, count, width, pitch, ct);
            if (!last.IsEmpty)
                PackedProjection.Project(last, input, scores[full..], count, width, pitch, ct);
            for (int i = 0; i < count; i++)
            {
                var row = scores.Slice(i * pitch, pitch);
                row[keys..].Fill(float.NegativeInfinity);
                if (relativeBias is null) Normalize(row, scale);
                else
                {
                    // Scale QK before adding the learned relative-position bias.
                    // Leave padded lanes masked, even on the last partial tile.
                    var bias = relativeBias.AsSpan(centre - j - i, keys);
                    int col = 0;
                    for (; col <= keys - 8; col += 8)
                        (Vector256.Create(row[col..]) * scale + Vector256.Create(bias[col..])).CopyTo(row[col..]);
                    for (; col < keys; col++) row[col] = row[col] * scale + bias[col];
                    Normalize(row, 1f);
                }
                if (keys != pitch) row[..keys].CopyTo(scores.Slice(i * keys, keys));
            }
            PackedProjection.Project(v, scores[..(count * keys)], output.Slice(start, count * width),
                count, keys, width, ct);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Normalize(Span<float> row, float scale)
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
        Span<float> output, int heads, int queries, int keys, int width, CancellationToken ct, float[]? relativeBias)
    {
        int workers = AvailableWorkers;
        if (workers <= 1) return false;
        Enter();
        fixed (float* qp = q, kp = k, vp = v, op = output)
        {
            _q = (nint)qp; _k = (nint)kp; _v = (nint)vp; _output = (nint)op;
            _relativeBias = relativeBias;
            _queries = queries; _keys = keys; _token = ct;
            _next = 0; _heads = heads; _width = width;
            try { RunWorkers(workers); }
            finally
            {
                _q = _k = _v = _output = 0;
                _token = default;
                _relativeBias = null;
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
            if (head >= _heads) return;
            int qLen = _queries * _heads * _width, kvLen = _keys * _heads * _width;
            Head(new((void*)_q, qLen), new((void*)_k, kvLen), new((void*)_v, kvLen),
                new((void*)_output, qLen), head, _heads, _queries, _keys, _width, _token, _relativeBias);
        }
    }
}
