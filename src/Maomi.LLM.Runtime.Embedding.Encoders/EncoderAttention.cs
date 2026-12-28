using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding.Encoders;

internal sealed class EncoderAttention(CpuScheduler scheduler, CpuKernelDispatch cpu,
    Func<IThreadPoolWorkItem, bool>? queue)
    : SpareCpuWork(scheduler, Math.Min(4, scheduler.MaxConcurrency), queue)
{
    private nint _q, _k, _v, _output, _bias;
    private int _total, _heads, _width, _next;
    private bool _local;
    private CancellationToken _token;

    // The frozen MPNet checkpoint has 16 buckets per direction. The table
    // contains only relative distances, never an input-dependent square.
    private static readonly byte[] Buckets = CreateBuckets();

    private static byte[] CreateBuckets()
    {
        var buckets = new byte[512];
        for (int d = 0; d < buckets.Length; d++)
            buckets[d] = (byte)(d < 8 ? d : Math.Min(15, 8 + (int)(Math.Log(d / 8.0) / Math.Log(16) * 8)));
        return buckets;
    }

    // Expand the 32 buckets once per model, not once per query or layer.
    // A row starting at centre - query supplies bias[key - query].
    internal static float[] ExpandBias(ReadOnlySpan<float> bias, int heads, int maxTokens)
    {
        if (bias.Length != 32 * heads || heads != 12 || maxTokens is < 1 or > 512)
            throw new ArgumentException("Invalid MPNet bias dimensions.");
        var table = new float[heads * (2 * maxTokens - 1)];
        for (int head = 0; head < heads; head++)
        {
            int centre = head * (2 * maxTokens - 1) + maxTokens - 1;
            for (int delta = 0; delta < maxTokens; delta++)
            {
                table[centre - delta] = bias[Buckets[delta] * heads + head];
                if (delta > 0)
                    table[centre + delta] = bias[(16 + Buckets[delta]) * heads + head];
            }
        }
        return table;
    }

    // Run consumes packed K/V exactly when this predicate holds. The final
    // single CLS query and the strict accumulation path use ordinary head rows.
    internal bool UsesPackedWindow(int total, int queries, bool local) =>
        local && total > 65 && queries == total && cpu.UsesFp32Fma;

    internal unsafe void Run(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        Span<float> output, Span<float> scores, int total, int queries, int heads, int width,
        bool local, ReadOnlySpan<float> bias, CancellationToken ct)
    {
        if (total is < 1 or > 512 || (queries != total && queries != 1) || heads != 12 ||
            width is not (32 or 64) || q.Length < queries * width * heads ||
            output.Length < queries * width * heads || k.Length != total * width * heads ||
            v.Length != k.Length || scores.Length < total || (!bias.IsEmpty && bias.Length != heads * 32) ||
            output.Overlaps(q) || output.Overlaps(k) || output.Overlaps(v) || output.Overlaps(bias))
            throw new ArgumentException("Invalid encoder attention shape.");

        int workers = queries >= 32 || (queries >= 12 && width == 32 && cpu.UsesFp32Fma)
            ? AvailableWorkers : 1;
        if (workers < 2)
        {
            Compute(q, k, v, output, scores, total, queries, heads, width, local, bias, 0, heads, ct);
            return;
        }

        // Each worker owns complete heads. All borrowers join before the
        // arena or mapped relative bias is released by this operation.
        ct.ThrowIfCancellationRequested();
        Enter();
        fixed (float* qp = q, kp = k, vp = v, op = output, bp = bias)
        {
            _q = (nint)qp; _k = (nint)kp; _v = (nint)vp;
            _output = (nint)op; _bias = (nint)bp;
            _total = total; _heads = heads; _width = width;
            _next = 0; _local = local; _token = ct;
            try { RunWorkers(workers); }
            finally
            {
                _q = _k = _v = _output = _bias = 0;
                _token = default;
                Exit();
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    protected override unsafe void Drain()
    {
        int length = _total * _heads * _width;
        Span<float> scores = stackalloc float[_total];
        while (!Failed)
        {
            int head = Interlocked.Increment(ref _next) - 1;
            if (head >= _heads) return;
            Compute(new((void*)_q, length), new((void*)_k, length), new((void*)_v, length),
                new((void*)_output, length), scores, _total, _total, _heads, _width, _local,
                new((void*)_bias, _bias == 0 ? 0 : 32 * _heads), head, head + 1, _token);
        }
    }

    private void Compute(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        Span<float> output, Span<float> scores, int total, int queries, int heads, int width,
        bool local, ReadOnlySpan<float> bias, int firstHead, int endHead, CancellationToken ct)
    {
        bool vector = cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported && width is 32 or 64;
        float scale = 1 / MathF.Sqrt(width);
        Span<float> relative = stackalloc float[bias.IsEmpty ? 0 : 2 * total - 1];
        for (int head = firstHead; head < endHead; head++)
        {
            var keys = k.Slice(head * total * width, total * width);
            var values = v.Slice(head * total * width, total * width);
            if (UsesPackedWindow(total, queries, local))
            {
                int offset = head * total * width;
                Window(q.Slice(offset, total * width), keys, values, output.Slice(offset, total * width),
                    total, width, scale, ct);
                continue;
            }
            if (!bias.IsEmpty)
            {
                for (int d = 0; d < total; d++)
                {
                    relative[total - 1 - d] = bias[Buckets[d] * heads + head];
                    if (d > 0) relative[total - 1 + d] = bias[(16 + Buckets[d]) * heads + head];
                }
            }

            for (int row = 0; row < queries; row++)
            {
                ct.ThrowIfCancellationRequested();
                int lo = local ? Math.Max(0, row - 64) : 0;
                int hi = local ? Math.Min(total, row + 65) : total;
                int start = (head * queries + row) * width;
                var query = q.Slice(start, width);
                if (cpu.UsesFp32Fma && width == 32 && total is >= 4 and < 32 && !local && bias.IsEmpty)
                {
                    ShortAttention(query, keys, values, scores[..total], output.Slice(start, width), scale);
                    continue;
                }
                int j = lo;
                if (vector && cpu.UsesFma && Fma.IsSupported)
                {
                    for (; j <= hi - 4; j += 4)
                        Four(query, keys.Slice(j * width, 4 * width), width).CopyTo(scores[j..]);
                }
                for (; j < hi; j++)
                    scores[j] = cpu.Dot(query, keys.Slice(j * width, width));
                float max = float.NegativeInfinity;
                for (j = lo; j < hi; j++)
                {
                    float score = scores[j] * scale;
                    if (!bias.IsEmpty) score += relative[total - 1 + j - row];
                    scores[j] = score;
                    max = Math.Max(max, score);
                }
                double sum = 0;
                for (j = lo; j < hi; j++)
                {
                    scores[j] = MathF.Exp(scores[j] - max);
                    sum += scores[j];
                }
                var dest = output.Slice(start, width);
                if (vector)
                {
                    Weighted(values, scores, dest, width, lo, hi, sum);
                    continue;
                }
                dest.Clear();
                for (j = lo; j < hi; j++)
                {
                    float probability = (float)(scores[j] / sum);
                    for (int d = 0; d < width; d++)
                        dest[d] += probability * values[j * width + d];
                }
            }
        }
    }

    // The same dot, MathF.Exp and ordered double sum as the general path.
    // Reuse the last complete four keys for a partial tail before scaling.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ShortAttention(ReadOnlySpan<float> query, ReadOnlySpan<float> keys,
        ReadOnlySpan<float> values, Span<float> scores, Span<float> output, float scale)
    {
        int total = scores.Length;
        var peak = Vector128.Create(float.NegativeInfinity);
        for (int i = 0; i < total; i += 4)
        {
            int start = Math.Min(i, total - 4);
            var logits = Four(query, keys.Slice(start * 32, 4 * 32), 32) * scale;
            logits.CopyTo(scores[start..]);
            peak = Sse.Max(peak, logits);
        }
        peak = Sse.Max(peak, Sse.Shuffle(peak, peak, 0x4e));
        float max = Sse.Max(peak, Sse.Shuffle(peak, peak, 0xb1)).ToScalar();
        double sum = 0;
        for (int i = 0; i < total; i++)
        {
            scores[i] = MathF.Exp(scores[i] - max);
            sum += scores[i];
        }
        Weighted(values, scores, output, 32, 0, total, sum);
    }

    // The union of six adjacent ±64 windows spans at most 134 keys. Align the
    // first and last panels for QK, then mask each row and use only live V rows.
    private static void Window(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> v,
        Span<float> output, int n, int width, float scale, CancellationToken ct)
    {
        int full = n & ~15;
        Span<float> tail = stackalloc float[full == n ? 0 : 16 * width];
        tail.Clear();
        for (int t = full; t < n; t++)
            for (int d = 0; d < width; d++) tail[d * 16 + t - full] = k[t * width + d];

        Span<float> scores = stackalloc float[6 * 160];
        for (int r = 0; r < n; r += 6)
        {
            int count = Math.Min(6, n - r);
            int lo = Math.Max(0, r - 64) & ~15;
            int hi = Math.Min(n, r + count + 64);
            int valid = hi - lo, pitch = (valid + 15) & ~15;
            int packed = Math.Min(full - lo, pitch);
            var input = q.Slice(r * width, count * width);
            PackedProjection.Project(k.Slice(lo * width, packed * width), input, scores, count, width, pitch, ct);
            if (packed < pitch)
                PackedProjection.Project(tail, input, scores[packed..], count, width, pitch, ct);
            for (int i = 0; i < count; i++)
            {
                var row = scores.Slice(i * pitch, pitch);
                row[..Math.Max(0, r + i - 64 - lo)].Fill(float.NegativeInfinity);
                row[Math.Min(valid, r + i + 65 - lo)..].Fill(float.NegativeInfinity);
                BertPackedAttention.Normalize(row, scale);
                if (valid != pitch) row[..valid].CopyTo(scores.Slice(i * valid, valid));
            }
            for (int d = 0; d < width; d += 16)
                PackedProjection.Project(v.Slice(d * n + lo * 16, valid * 16), scores[..(count * valid)],
                    output[(r * width + d)..], count, valid, width, ct);
        }
    }

    // Exactly the dispatcher's eight-lane dot order, horizontally reduced
    // across four contiguous keys instead of extracting 32 individual lanes.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Four(ReadOnlySpan<float> query, ReadOnlySpan<float> keys, int width)
    {
        ref float q = ref MemoryMarshal.GetReference(query);
        ref float k = ref MemoryMarshal.GetReference(keys);
        Vector256<float> a = default, b = default, c = default, d = default;
        for (int i = 0; i < width; i += 8)
        {
            var x = Vector256.LoadUnsafe(ref q, (nuint)i);
            a = Fma.MultiplyAdd(x, Vector256.LoadUnsafe(ref k, (nuint)i), a);
            b = Fma.MultiplyAdd(x, Vector256.LoadUnsafe(ref k, (nuint)(i + width)), b);
            c = Fma.MultiplyAdd(x, Vector256.LoadUnsafe(ref k, (nuint)(i + 2 * width)), c);
            d = Fma.MultiplyAdd(x, Vector256.LoadUnsafe(ref k, (nuint)(i + 3 * width)), d);
        }
        var ab = Avx.UnpackLow(a, b);
        var cd = Avx.UnpackLow(c, d);
        var x0 = Avx.Shuffle(ab, cd, 0x44);
        var x1 = Avx.Shuffle(ab, cd, 0xee);
        ab = Avx.UnpackHigh(a, b);
        cd = Avx.UnpackHigh(c, d);
        var x2 = Avx.Shuffle(ab, cd, 0x44);
        var x3 = Avx.Shuffle(ab, cd, 0xee);
        return Vector128<float>.Zero + x0.GetLower() + x1.GetLower() + x2.GetLower() + x3.GetLower()
            + x0.GetUpper() + x1.GetUpper() + x2.GetUpper() + x3.GetUpper();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Weighted(ReadOnlySpan<float> values, ReadOnlySpan<float> scores,
        Span<float> output, int width, int lo, int hi, double sum)
    {
        ref float v = ref MemoryMarshal.GetReference(values);
        Vector256<float> a = default, b = default, c = default, d = default;
        Vector256<float> e = default, f = default, g = default, h = default;
        for (int j = lo; j < hi; j++)
        {
            var p = Vector256.Create((float)(scores[j] / sum));
            ref float x = ref Unsafe.Add(ref v, j * width);
            a += p * Vector256.LoadUnsafe(ref x);
            b += p * Vector256.LoadUnsafe(ref x, 8);
            c += p * Vector256.LoadUnsafe(ref x, 16);
            d += p * Vector256.LoadUnsafe(ref x, 24);
            if (width == 32) continue;
            e += p * Vector256.LoadUnsafe(ref x, 32);
            f += p * Vector256.LoadUnsafe(ref x, 40);
            g += p * Vector256.LoadUnsafe(ref x, 48);
            h += p * Vector256.LoadUnsafe(ref x, 56);
        }
        a.CopyTo(output); b.CopyTo(output[8..]); c.CopyTo(output[16..]); d.CopyTo(output[24..]);
        if (width == 32) return;
        e.CopyTo(output[32..]); f.CopyTo(output[40..]); g.CopyTo(output[48..]); h.CopyTo(output[56..]);
    }
}
