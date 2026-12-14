using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

// Verdict runs each sequence separately, with no padding or segment boundaries.
// All 12 heads see every token. Repack just one head into the unused norm buffer.
internal static class VerdictAttention
{
    private const int Width = 32, Hidden = 384, Batch = 12;

    internal static bool TryRun(CpuKernelDispatch cpu, ReadOnlySpan<float> q, ReadOnlySpan<float> k,
        ReadOnlySpan<float> v, Span<float> output, Span<float> work, int n, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || n is < 12 or > 512 ||
            q.Length != n * Hidden || k.Length != q.Length || v.Length != q.Length ||
            output.Length != q.Length || work.Length < n * (3 * Width + Batch + 6)) return false;
        if (q.Overlaps(work) || k.Overlaps(work) || v.Overlaps(work) || output.Overlaps(work) ||
            q.Overlaps(output) || k.Overlaps(output) || v.Overlaps(output))
            throw new ArgumentException("Verdict attention buffers must be disjoint.");

        int size = n * Width;
        var queries = work[..size];
        var keys = work.Slice(size, size);
        var values = work.Slice(2 * size, size);
        var scores = work.Slice(3 * size, Batch * n);
        var weights = MemoryMarshal.Cast<float, double>(work.Slice(3 * size + Batch * n, 6 * n));
        float scale = 1 / MathF.Sqrt(Width);
        for (int head = 0; head < Hidden; head += Width)
        {
            for (int row = 0; row < n; row++)
            {
                if ((row & 63) == 0) ct.ThrowIfCancellationRequested();
                int src = row * Hidden + head, dst = row * Width;
                q.Slice(src, Width).CopyTo(queries[dst..]);
                k.Slice(src, Width).CopyTo(keys[dst..]);
                v.Slice(src, Width).CopyTo(values[dst..]);
            }
            for (int row = 0; row < n; row += Batch)
            {
                int rows = Math.Min(Batch, n - row);
                var dots = scores[..(rows * n)];
                if (!MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(keys),
                    queries.Slice(row * Width, rows * Width), dots, rows, ct))
                    throw new InvalidOperationException("Unexpected Verdict projection shape.");
                for (int i = 0; i < rows; i += 3)
                {
                    ct.ThrowIfCancellationRequested();
                    int group = Math.Min(3, rows - i);
                    for (int r = 0; r < group; r++)
                    {
                        var line = dots.Slice((i + r) * n, n);
                        double max = double.NegativeInfinity;
                        for (int j = 0; j < n; j++) max = Math.Max(max, line[j] *= scale);
                        double sum = 0;
                        for (int j = 0; j < n; j++) sum += line[j] = (float)Math.Exp(line[j] - max);
                        for (int j = 0; j < n; j++) weights[r * n + j] = line[j] / sum;
                    }
                    var dest = output[((row + i) * Hidden + head)..];
                    if (group == 3) ThreeRows(values, weights, n, dest);
                    else
                        for (int r = 0; r < group; r++)
                            for (int d = 0; d < Width; d += 4)
                            {
                                var sum = Vector256<double>.Zero;
                                for (int j = 0; j < n; j++)
                                    sum += Vector256.Create(weights[r * n + j]) *
                                        Avx.ConvertToVector256Double(Vector128.Create(values.Slice(j * Width + d, 4)));
                                Avx.ConvertToVector128Single(sum).CopyTo(dest[(r * Hidden + d)..]);
                            }
                }
            }
        }
        CpuDecisionMath.Finite(output, ct);
        return true;
    }

    // Each widened V vector feeds three queries, in the scalar key order.
    private static void ThreeRows(ReadOnlySpan<float> values, ReadOnlySpan<double> weights, int n, Span<float> dest)
    {
        for (int d = 0; d < Width; d += 16)
        {
            Vector256<double> a0 = default, a1 = default, a2 = default, a3 = default;
            Vector256<double> b0 = default, b1 = default, b2 = default, b3 = default;
            Vector256<double> c0 = default, c1 = default, c2 = default, c3 = default;
            for (int j = 0; j < n; j++)
            {
                var data = values.Slice(j * Width + d, 16);
                var a = Vector256.Create(weights[j]);
                var b = Vector256.Create(weights[n + j]);
                var c = Vector256.Create(weights[2 * n + j]);
                var x = Avx.ConvertToVector256Double(Vector128.Create(data[..4]));
                a0 += a * x; b0 += b * x; c0 += c * x;
                x = Avx.ConvertToVector256Double(Vector128.Create(data[4..8]));
                a1 += a * x; b1 += b * x; c1 += c * x;
                x = Avx.ConvertToVector256Double(Vector128.Create(data[8..12]));
                a2 += a * x; b2 += b * x; c2 += c * x;
                x = Avx.ConvertToVector256Double(Vector128.Create(data[12..]));
                a3 += a * x; b3 += b * x; c3 += c * x;
            }
            Store(dest[d..], a0, a1, a2, a3);
            Store(dest[(Hidden + d)..], b0, b1, b2, b3);
            Store(dest[(2 * Hidden + d)..], c0, c1, c2, c3);
        }
    }

    private static void Store(Span<float> dest, Vector256<double> a, Vector256<double> b, Vector256<double> c, Vector256<double> d)
    {
        Avx.ConvertToVector128Single(a).CopyTo(dest);
        Avx.ConvertToVector128Single(b).CopyTo(dest[4..]);
        Avx.ConvertToVector128Single(c).CopyTo(dest[8..]);
        Avx.ConvertToVector128Single(d).CopyTo(dest[12..]);
    }
}
