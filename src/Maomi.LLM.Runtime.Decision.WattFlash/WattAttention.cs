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
        ReadOnlySpan<int> segments, bool local, CancellationToken ct)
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

        int size = n * Width;
        var queries = work[..size];
        var keys = work.Slice(size, size);
        var values = work.Slice(2 * size, size);
        var scores = work.Slice(3 * size, Batch * n);
        var weights = MemoryMarshal.Cast<float, double>(work.Slice(3 * size + Batch * n, 6 * n));
        for (int head = 0; head < Heads; head++)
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
                    v.Slice(row * 3 * Hidden + head * Width, Width).CopyTo(values[dst..]);
                }
                int batch = local ? 3 : Batch;
                for (int row = first; row < limit; row += batch)
                {
                    ct.ThrowIfCancellationRequested();
                    int rows = Math.Min(batch, limit - row);
                    int lo = local ? Math.Max(0, row - Radius) : 0;
                    int hi = local ? Math.Min(limit, row + rows + Radius) : limit;
                    int count = hi - lo;
                    var dots = scores[..(rows * count)];
                    var input = queries.Slice(row * Width, rows * Width);
                    var panel = keys.Slice(lo * Width, count * Width);
                    if (!MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(panel), input, dots, rows, ct))
                    {
                        for (int i = 0; i < rows; i++)
                            for (int j = 0; j < count; j++)
                                dots[i * count + j] = cpu.Dot(input.Slice(i * Width, Width), panel.Slice(j * Width, Width));
                    }
                    for (int i = 0; i < rows; i += 3)
                    {
                        int group = Math.Min(3, rows - i);
                        for (int r = 0; r < group; r++)
                        {
                            int center = row + i + r - lo;
                            int from = local ? Math.Max(0, center - Radius) : 0;
                            int to = local ? Math.Min(count, center + Radius + 1) : count;
                            Normalize(dots.Slice((i + r) * count, count), weights.Slice(r * count, count), from, to, ct);
                        }
                        var dest = output[((start + row - first + i) * Hidden + head * Width)..];
                        var data = values.Slice(lo * Width, count * Width);
                        if (group == 3) ReduceThree(data, weights, count, dest, ct);
                        else
                            for (int r = 0; r < group; r++)
                                ReduceOne(data, weights.Slice(r * count, count), dest[(r * Hidden)..], ct);
                    }
                }
                start = end;
            }
        }
        CpuDecisionMath.Finite(output, ct);
        return true;
    }

    private static void Normalize(Span<float> scores, Span<double> weights, int from, int to, CancellationToken ct)
    {
        // Preserve the reference's FP32 scale/exponential and FP64 denominator.
        double max = double.NegativeInfinity;
        for (int j = from; j < to; j++)
        {
            scores[j] *= 0.125f;
            max = Math.Max(max, scores[j]);
        }
        double sum = 0;
        for (int j = from; j < to; j++)
        {
            if ((j & 255) == 0) ct.ThrowIfCancellationRequested();
            scores[j] = (float)Math.Exp(scores[j] - max);
            sum += scores[j];
        }
        weights[..from].Clear();
        for (int j = from; j < to; j++) weights[j] = scores[j] / sum;
        weights[to..].Clear();
    }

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

    // Three queries reuse each conversion of a value vector. Iterate a 16 KiB
    // panel at a time so all four passes stay in L1, in original key order.
    private static void ReduceThree(ReadOnlySpan<float> values, ReadOnlySpan<double> weights, int count,
        Span<float> output, CancellationToken ct)
    {
        Span<Vector256<double>> sums = stackalloc Vector256<double>[48];
        sums.Clear();
        for (int start = 0; start < count; start += 64)
        {
            ct.ThrowIfCancellationRequested();
            int end = Math.Min(start + 64, count);
            for (int d = 0; d < 16; d += 4)
            {
                var a0 = sums[d]; var a1 = sums[d + 1]; var a2 = sums[d + 2]; var a3 = sums[d + 3];
                var b0 = sums[d + 16]; var b1 = sums[d + 17]; var b2 = sums[d + 18]; var b3 = sums[d + 19];
                var c0 = sums[d + 32]; var c1 = sums[d + 33]; var c2 = sums[d + 34]; var c3 = sums[d + 35];
                for (int j = start; j < end; j++)
                {
                    var block = values.Slice(j * Width + d * 4, 16);
                    var w0 = Vector256.Create(weights[j]);
                    var w1 = Vector256.Create(weights[count + j]);
                    var w2 = Vector256.Create(weights[2 * count + j]);
                    var x = Avx.ConvertToVector256Double(Vector128.Create(block[..4]));
                    a0 += x * w0; b0 += x * w1; c0 += x * w2;
                    x = Avx.ConvertToVector256Double(Vector128.Create(block[4..8]));
                    a1 += x * w0; b1 += x * w1; c1 += x * w2;
                    x = Avx.ConvertToVector256Double(Vector128.Create(block[8..12]));
                    a2 += x * w0; b2 += x * w1; c2 += x * w2;
                    x = Avx.ConvertToVector256Double(Vector128.Create(block[12..]));
                    a3 += x * w0; b3 += x * w1; c3 += x * w2;
                }
                sums[d] = a0; sums[d + 1] = a1; sums[d + 2] = a2; sums[d + 3] = a3;
                sums[d + 16] = b0; sums[d + 17] = b1; sums[d + 18] = b2; sums[d + 19] = b3;
                sums[d + 32] = c0; sums[d + 33] = c1; sums[d + 34] = c2; sums[d + 35] = c3;
            }
        }
        for (int row = 0; row < 3; row++)
            for (int d = 0; d < 16; d++)
                Avx.ConvertToVector128Single(sums[row * 16 + d]).CopyTo(output[(row * Hidden + d * 4)..]);
    }
}
