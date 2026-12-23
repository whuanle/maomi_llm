using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Decision.WattFlash;

// WattLayout assigns continuous positions to the state, then resets every
// question to stateLength. For one head, pack [state | current question] so
// that both the global mask and each radius-64 window are contiguous ranges.
internal static class WattAttention
{
    private const int Width = 64, Heads = 6, Hidden = Heads * Width;
    private const int Radius = 64, Batch = 12;

    internal static bool TryRun(CpuKernelDispatch cpu, ReadOnlySpan<float> q, ReadOnlySpan<float> k,
        ReadOnlySpan<float> v, Span<float> output, Span<float> work, ReadOnlySpan<int> positions,
        ReadOnlySpan<int> segments, bool local, CancellationToken ct, bool lastLayer = false)
    {
        int n = segments.Length;
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || n is < 16 or > 8192 ||
            positions.Length != n || segments[0] != 0 || q.Length != n * Hidden || k.Length != q.Length ||
            v.Length != (n - 1) * 3 * Hidden + Hidden || output.Length != q.Length ||
            work.Length < n * (3 * Width + Batch + 6)) return false;
        if (q.Overlaps(work) || k.Overlaps(work) || v.Overlaps(work) || output.Overlaps(work) ||
            q.Overlaps(output) || k.Overlaps(output) || v.Overlaps(output))
            throw new ArgumentException("Watt attention buffers must be disjoint.");
        ct.ThrowIfCancellationRequested();
        int state = 0;
        while (state < n && segments[state] == 0) state++;
        int position = 0;
        for (int i = 0; i < n; i++)
        {
            if (i > 0 && segments[i] != segments[i - 1])
            {
                if (segments[i] <= segments[i - 1]) return false;
                position = state;
            }
            if (positions[i] != position++) return false;
        }

        RunHeads(cpu, q, k, v, 3 * Hidden, output, work, segments, state, 0, Heads, local, ct, lastLayer: lastLayer);
        CheckOutput(output, state, lastLayer, ct);
        return true;
    }

    internal static void CheckOutput(ReadOnlySpan<float> output, int state, bool lastLayer, CancellationToken ct)
    {
        if (lastLayer)
        {
            WattElementwise.Finite(output[..Hidden], ct);
            output = output[(state * Hidden)..];
        }
        WattElementwise.Finite(output, ct);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void RunHeads(CpuKernelDispatch cpu, ReadOnlySpan<float> q, ReadOnlySpan<float> k,
        ReadOnlySpan<float> v, int valueStride, Span<float> output, Span<float> work, ReadOnlySpan<int> segments,
        int state, int firstHead, int headCount, bool local, CancellationToken ct,
        int queryHalf = -1, bool lastLayer = false)
    {
        int n = segments.Length;
        int size = n * Width;
        var queries = work[..size];
        var keys = work.Slice(size, size);
        var values = work.Slice(2 * size, size);
        var scores = work.Slice(3 * size, Batch * n);
        var weights = MemoryMarshal.Cast<float, double>(work.Slice(3 * size + Batch * n, 6 * n));
        bool fma = cpu.UsesFma && Fma.IsSupported;
        for (int head = firstHead; head < firstHead + headCount; head++)
        {
            int start = 0;
            while (start < n)
            {
                int end = start + 1;
                while (end < n && segments[end] == segments[start]) end++;
                int first = start == 0 ? 0 : state;
                int limit = first + end - start;
                for (int row = start; row < end; row++)
                {
                    if ((row & 63) == 0) ct.ThrowIfCancellationRequested();
                    int src = row * Hidden + head * Width, dst = (first + row - start) * Width;
                    q.Slice(src, Width).CopyTo(queries[dst..]);
                    k.Slice(src, Width).CopyTo(keys[dst..]);
                    v.Slice(row * valueStride + head * Width, Width).CopyTo(values[dst..]);
                }
                int batch = local ? 3 : Batch;
                // Split only the query range. Both workers retain all keys and
                // values for this segment and preserve the original window.
                int middle = first + ((limit - first) / 6) * 3;
                int begin = queryHalf == 1 ? middle : first;
                int stop = queryHalf == 0 ? middle : limit;
                // Only state row zero survives the final layer's compaction.
                // Keep all state keys and values for every question segment.
                if (lastLayer && start == 0) stop = Math.Min(stop, 1);
                for (int row = begin; row < stop; row += batch)
                {
                    ct.ThrowIfCancellationRequested();
                    int rows = Math.Min(batch, stop - row);
                    int lo = local ? Math.Max(0, row - Radius) : 0;
                    int hi = local ? Math.Min(limit, row + rows + Radius) : limit;
                    int count = hi - lo;
                    var dots = scores[..(rows * count)];
                    var input = queries.Slice(row * Width, rows * Width);
                    var panel = keys.Slice(lo * Width, count * Width);
                    if (fma && rows >= 3 && count >= 4)
                    {
                        for (int r = 0; r < rows;)
                        {
                            r = Math.Min(r, rows - 3);
                            for (int j = 0; j < count;)
                            {
                                if ((j & 255) == 0) ct.ThrowIfCancellationRequested();
                                j = Math.Min(j, count - 4);
                                WattDot.Tile(in panel[j * Width], in input[r * Width], ref dots[r * count + j], Width, count);
                                j += 4;
                            }
                            r += 3;
                        }
                    }
                    else if (!MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(panel), input, dots, rows, ct))
                    {
                        for (int i = 0; i < rows; i++)
                            for (int j = 0; j < count; j++)
                                dots[i * count + j] = cpu.Dot(input.Slice(i * Width, Width), panel.Slice(j * Width, Width));
                    }
                    for (int i = 0; i < rows; i += 3)
                    {
                        int group = Math.Min(3, rows - i);
                        bool fast = cpu.UsesFp32Fma && group == 3;
                        var tile = dots.Slice(i * count, group * count);
                        for (int r = 0; r < group; r++)
                        {
                            int center = row + i + r - lo;
                            int from = local ? Math.Max(0, center - Radius) : 0;
                            int to = local ? Math.Min(count, center + Radius + 1) : count;
                            var scoresRow = tile.Slice(r * count, count);
                            if (fast)
                            {
                                scoresRow[..from].Clear();
                                Softmax(scoresRow[from..to]);
                                scoresRow[to..].Clear();
                            }
                            else Normalize(scoresRow, weights.Slice(r * count, count), from, to, fma, ct);
                        }
                        var dest = output[((start + row - first + i) * Hidden + head * Width)..];
                        var data = values.Slice(lo * Width, count * Width);
                        if (fast) ReduceFloat(data, tile, count, dest, ct);
                        else if (group == 3) ReduceThree(data, weights, count, dest, ct);
                        else
                            for (int r = 0; r < group; r++)
                                ReduceOne(data, weights.Slice(r * count, count), dest[(r * Hidden)..], ct);
                    }
                }
                start = end;
            }
        }
    }

    // Each Watt head has 64 values. Reuse each 32-value half for three
    // independent queries with a common window of keys and zero masked weights.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ReduceFloat(ReadOnlySpan<float> values, ReadOnlySpan<float> scores,
        int n, Span<float> output, CancellationToken ct)
    {
        ref float a = ref MemoryMarshal.GetReference(scores);
        ref float b = ref Unsafe.Add(ref a, n);
        ref float c = ref Unsafe.Add(ref b, n);
        for (int d = 0; d < Width; d += 32)
        {
            ref float data = ref Unsafe.Add(ref MemoryMarshal.GetReference(values), d);
            var dest = output[d..];
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
            Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
            for (nuint j = 0; j < (nuint)n; j++)
            {
                if ((j & 255) == 0) ct.ThrowIfCancellationRequested();
                var wa = Vector256.Create(Unsafe.Add(ref a, j));
                var wb = Vector256.Create(Unsafe.Add(ref b, j));
                var wc = Vector256.Create(Unsafe.Add(ref c, j));
                var x = Vector256.LoadUnsafe(ref data, j * Width);
                a0 = Fma.MultiplyAdd(wa, x, a0);
                b0 = Fma.MultiplyAdd(wb, x, b0);
                c0 = Fma.MultiplyAdd(wc, x, c0);
                x = Vector256.LoadUnsafe(ref data, j * Width + 8);
                a1 = Fma.MultiplyAdd(wa, x, a1);
                b1 = Fma.MultiplyAdd(wb, x, b1);
                c1 = Fma.MultiplyAdd(wc, x, c1);
                x = Vector256.LoadUnsafe(ref data, j * Width + 16);
                a2 = Fma.MultiplyAdd(wa, x, a2);
                b2 = Fma.MultiplyAdd(wb, x, b2);
                c2 = Fma.MultiplyAdd(wc, x, c2);
                x = Vector256.LoadUnsafe(ref data, j * Width + 24);
                a3 = Fma.MultiplyAdd(wa, x, a3);
                b3 = Fma.MultiplyAdd(wb, x, b3);
                c3 = Fma.MultiplyAdd(wc, x, c3);
            }
            StoreFloat(dest, a0, a1, a2, a3);
            StoreFloat(dest[Hidden..], b0, b1, b2, b3);
            StoreFloat(dest[(2 * Hidden)..], c0, c1, c2, c3);
        }
    }

    private static void StoreFloat(Span<float> dest, Vector256<float> a, Vector256<float> b,
        Vector256<float> c, Vector256<float> d)
    {
        a.CopyTo(dest);
        b.CopyTo(dest[8..]);
        c.CopyTo(dest[16..]);
        d.CopyTo(dest[24..]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Softmax(Span<float> scores)
    {
        const float scale = 0.125f;
        var maximum = Vector256.Create(float.NegativeInfinity);
        int i = 0;
        for (; i <= scores.Length - 8; i += 8)
            maximum = Avx.Max(maximum, Vector256.Create(scores[i..]));
        var half = Sse.Max(maximum.GetLower(), maximum.GetUpper());
        half = Sse.Max(half, Sse.Shuffle(half, half, 0x4e));
        float max = MathF.Max(half[0], half[1]);
        for (; i < scores.Length; i++) max = MathF.Max(max, scores[i]);

        var sum = Vector256<float>.Zero;
        i = 0;
        for (; i <= scores.Length - 8; i += 8)
        {
            var x = (Vector256.Create(scores[i..]) - Vector256.Create(max)) * scale;
            var e = WattElementwise.ExpFloat(x);
            e.CopyTo(scores[i..]);
            sum += e;
        }
        float total = Vector256.Sum(sum);
        for (; i < scores.Length; i++)
            total += scores[i] = MathF.Exp((scores[i] - max) * scale);
        float inverse = 1 / total;
        i = 0;
        for (; i <= scores.Length - 8; i += 8)
            (Vector256.Create(scores[i..]) * inverse).CopyTo(scores[i..]);
        for (; i < scores.Length; i++) scores[i] *= inverse;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Normalize(Span<float> scores, Span<double> weights, int from, int to, bool fma, CancellationToken ct)
    {
        // Preserve the reference's FP32 scale/exponential and FP64 denominator.
        // Scale and find the maximum in groups of eight. A non-finite score
        // will still propagate through the exponential sum to the output check.
        var maxima = Vector256.Create(float.NegativeInfinity);
        int j = from;
        for (; j <= to - 8; j += 8)
        {
            var scaled = Vector256.Create(scores.Slice(j, 8)) * 0.125f;
            scaled.CopyTo(scores[j..]);
            maxima = Avx.Max(maxima, scaled);
        }
        var halves = Sse.Max(maxima.GetLower(), maxima.GetUpper());
        halves = Sse.Max(halves, Sse.MoveHighToLow(halves, halves));
        double max = Math.Max(halves[0], halves[1]);
        for (; j < to; j++) max = Math.Max(max, scores[j] *= 0.125f);

        double sum = 0;
        j = from;
        if (fma)
        {
            var peak = Vector256.Create(max);
            for (; j <= to - 4; j += 4)
            {
                if ((j & 255) < 4) ct.ThrowIfCancellationRequested();
                var shifted = Avx.ConvertToVector256Double(Vector128.Create(scores.Slice(j, 4))) - peak;
                var exp = WattElementwise.ExpNegative(shifted);
                // Converting a normal double to float removes 29 significand
                // bits. Re-evaluate halfway cases and subnormals with Math.Exp.
                const long halfUlp = 1L << 28;
                var low = exp.AsInt64() & Vector256.Create(2 * halfUlp - 1);
                var distance = Vector256.Abs(low - Vector256.Create(halfUlp));
                if (!Vector256.GreaterThanAll(distance, Vector256.Create(8L)) ||
                    !Vector256.GreaterThanAll(exp, Vector256.Create((double)BitConverter.Int32BitsToSingle(1 << 23))))
                    exp = Vector256.Create(Math.Exp(shifted[0]), Math.Exp(shifted[1]), Math.Exp(shifted[2]), Math.Exp(shifted[3]));
                var values = Avx.ConvertToVector128Single(exp);
                values.CopyTo(scores[j..]);
                // Keep the same summation order as the scalar fallback.
                sum += values[0];
                sum += values[1];
                sum += values[2];
                sum += values[3];
            }
        }
        for (; j < to; j++)
        {
            if ((j & 255) == 0) ct.ThrowIfCancellationRequested();
            scores[j] = (float)Math.Exp(scores[j] - max);
            sum += scores[j];
        }
        weights[..from].Clear();
        var denominator = Vector256.Create(sum);
        j = from;
        for (; j <= to - 4; j += 4)
        {
            var values = Avx.ConvertToVector256Double(Vector128.Create(scores.Slice(j, 4)));
            (values / denominator).CopyTo(weights[j..]);
        }
        for (; j < to; j++) weights[j] = scores[j] / sum;
        weights[to..].Clear();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ReduceOne(ReadOnlySpan<float> values, ReadOnlySpan<double> weights,
        Span<float> output, CancellationToken ct)
    {
        for (int d = 0; d < Width; d += 4)
        {
            ct.ThrowIfCancellationRequested();
            var sum = Vector256<double>.Zero;
            for (int j = 0; j < weights.Length; j++)
                sum += Vector256.Create(weights[j]) * Avx.ConvertToVector256Double(Vector128.Create(values.Slice(j * Width + d, 4)));
            Avx.ConvertToVector128Single(sum).CopyTo(output[d..]);
        }
    }

    // Carry four column vectors per query over the entire reduction.
    // Keys are always visited in their original order.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ReduceThree(ReadOnlySpan<float> values, ReadOnlySpan<double> weights, int count,
        Span<float> output, CancellationToken ct)
    {
        var first = weights[..count];
        var second = weights.Slice(count, count);
        var third = weights.Slice(2 * count, count);
        for (int d = 0; d < Width; d += 16)
        {
            ct.ThrowIfCancellationRequested();
            Vector256<double> a0 = default, a1 = default, a2 = default, a3 = default;
            Vector256<double> b0 = default, b1 = default, b2 = default, b3 = default;
            Vector256<double> c0 = default, c1 = default, c2 = default, c3 = default;
            for (int j = 0; j < count; j++)
            {
                var block = values.Slice(j * Width + d, 16);
                var w0 = Vector256.Create(first[j]);
                var w1 = Vector256.Create(second[j]);
                var w2 = Vector256.Create(third[j]);
                var x = Avx.ConvertToVector256Double(Vector128.Create(block[..4]));
                a0 += x * w0; b0 += x * w1; c0 += x * w2;
                x = Avx.ConvertToVector256Double(Vector128.Create(block[4..8]));
                a1 += x * w0; b1 += x * w1; c1 += x * w2;
                x = Avx.ConvertToVector256Double(Vector128.Create(block[8..12]));
                a2 += x * w0; b2 += x * w1; c2 += x * w2;
                x = Avx.ConvertToVector256Double(Vector128.Create(block[12..]));
                a3 += x * w0; b3 += x * w1; c3 += x * w2;
            }
            Store(output[d..], a0, a1, a2, a3);
            Store(output[(Hidden + d)..], b0, b1, b2, b3);
            Store(output[(2 * Hidden + d)..], c0, c1, c2, c3);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Store(Span<float> output, Vector256<double> v0, Vector256<double> v1,
        Vector256<double> v2, Vector256<double> v3)
    {
        Avx.ConvertToVector128Single(v0).CopyTo(output);
        Avx.ConvertToVector128Single(v1).CopyTo(output[4..]);
        Avx.ConvertToVector128Single(v2).CopyTo(output[8..]);
        Avx.ConvertToVector128Single(v3).CopyTo(output[12..]);
    }
}
