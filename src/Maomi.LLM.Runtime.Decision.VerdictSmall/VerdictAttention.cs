using System.Runtime.CompilerServices;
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
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || n is < 4 or > 512 ||
            q.Length != n * Hidden || k.Length != q.Length || v.Length != q.Length ||
            output.Length != q.Length || work.Length < n * (cpu.UsesFp32Fma && n >= 32 ? 96 : 82)) return false;
        if (q.Overlaps(work) || k.Overlaps(work) || v.Overlaps(work) || output.Overlaps(work) ||
            q.Overlaps(output) || k.Overlaps(output) || v.Overlaps(output))
            throw new ArgumentException("Verdict attention buffers must be disjoint.");

        RunHeads(cpu, q, k, v, output, work, n, 0, Hidden / Width, ct);
        CheckFinite(output, ct);
        return true;
    }

    // At most four workers share 384 floats per token. Pack only K/V and
    // the current query tile. A 16-key panel can require 15 extra rows,
    // which fits in the 96 floats per token once the sequence reaches 32.
    internal static void RunHeads(CpuKernelDispatch cpu, ReadOnlySpan<float> q, ReadOnlySpan<float> k,
        ReadOnlySpan<float> v, Span<float> output, Span<float> work, int n, int firstHead, int headCount,
        CancellationToken ct)
    {
        int size = n * Width;
        Span<float> queries = stackalloc float[Batch * Width];
        bool panels = cpu.UsesFp32Fma && n >= 32;
        if (panels && work.Length < n * 96)
            throw new ArgumentException("Insufficient Verdict key panel space.");
        int keyLength = panels ? (n + 15) / 16 * 16 * Width : size;
        var keys = work[..keyLength];
        var values = work.Slice(keyLength, size);
        var scores = work.Slice(keyLength + size, Batch * n);
        var weights = panels ? default : MemoryMarshal.Cast<float, double>(work.Slice(2 * size + Batch * n, 6 * n));
        bool fma = cpu.UsesFma && Fma.IsSupported;
        for (int head = firstHead * Width; head < (firstHead + headCount) * Width; head += Width)
        {
            if (panels)
                VerdictPanels.Pack(k[head..], keys, Width, Hidden, n, ct);
            for (int row = 0; row < n; row++)
            {
                if ((row & 63) == 0) ct.ThrowIfCancellationRequested();
                int src = row * Hidden + head, dst = row * Width;
                if (!panels) k.Slice(src, Width).CopyTo(keys[dst..]);
                v.Slice(src, Width).CopyTo(values[dst..]);
            }
            for (int start = 0; start < n; start += Batch)
            {
                // Recompute at most five queries to finish a full six-row tile.
                int row = panels ? Math.Min(start, n - 6) : start;
                int rows = Math.Min(Batch, n - row);
                var dots = scores[..(rows * n)];
                for (int i = 0; i < rows; i++)
                    q.Slice((row + i) * Hidden + head, Width).CopyTo(queries[(i * Width)..]);
                if (panels)
                    VerdictPanels.Multiply(keys, queries, dots, rows, Width, n, ct);
                else if (fma)
                    DotProducts(keys, queries[..(rows * Width)], dots, n);
                else if (!MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(keys),
                    queries[..(rows * Width)], dots, rows, ct))
                    throw new InvalidOperationException("Unexpected Verdict projection shape.");
                if (cpu.UsesFp32Fma && rows >= 3)
                {
                    AttendFloat(dots, values, output[(row * Hidden + head)..], rows, n, ct);
                    continue;
                }
                for (int i = 0; i < rows; i += 3)
                {
                    ct.ThrowIfCancellationRequested();
                    int group = Math.Min(3, rows - i);
                    for (int r = 0; r < group; r++)
                        Normalize(dots.Slice((i + r) * n, n), weights.Slice(r * n, n), fma);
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
    }

    // Scores are already contiguous by query. Normalize in place, then stream
    // each 32-wide value once for three independent rows of the same head.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AttendFloat(Span<float> scores, ReadOnlySpan<float> values, Span<float> dest,
        int rows, int n, CancellationToken ct)
    {
        for (int r = 0; r < rows; r++)
            Softmax(scores.Slice(r * n, n));

        ref float data = ref MemoryMarshal.GetReference(values);
        ref float first = ref MemoryMarshal.GetReference(scores);
        for (int r = 0; r < rows; r += 3)
        {
            ct.ThrowIfCancellationRequested();
            int start = Math.Min(r, rows - 3);
            ref float a = ref Unsafe.Add(ref first, start * n);
            ref float b = ref Unsafe.Add(ref a, n);
            ref float c = ref Unsafe.Add(ref b, n);
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
            Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
            for (nuint j = 0; j < (nuint)n; j++)
            {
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
            StoreFloat(dest[(start * Hidden)..], a0, a1, a2, a3);
            StoreFloat(dest[((start + 1) * Hidden)..], b0, b1, b2, b3);
            StoreFloat(dest[((start + 2) * Hidden)..], c0, c1, c2, c3);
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
        float scale = 1 / MathF.Sqrt(Width);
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
            var e = VerdictActivation.ExpFloat(x);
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

    internal static void CheckFinite(ReadOnlySpan<float> output, CancellationToken ct)
    {
        for (int i = 0; i < output.Length; i += 8)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            if (!Vector256.LessThanAll(Vector256.Abs(Vector256.Create(output.Slice(i, 8))), Vector256.Create(float.PositiveInfinity)))
                throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite model computation.", "weights");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Normalize(Span<float> scores, Span<double> weights, bool fma)
    {
        int n = scores.Length;
        float scale = 1 / MathF.Sqrt(Width);
        var maximum = Vector256.Create(float.NegativeInfinity);
        int i = 0;
        for (; i <= n - 8; i += 8)
        {
            var scaled = Vector256.Create(scores.Slice(i, 8)) * scale;
            scaled.CopyTo(scores[i..]);
            maximum = Avx.Max(maximum, scaled);
        }
        var half = Sse.Max(maximum.GetLower(), maximum.GetUpper());
        half = Sse.Max(half, Sse.Shuffle(half, half, 0x4e));
        double max = Math.Max(half[0], half[1]);
        for (; i < n; i++) max = Math.Max(max, scores[i] *= scale);
        double sum = 0;
        i = 0;
        if (fma)
        {
            var offset = Vector256.Create(max);
            for (; i <= n - 4; i += 4)
            {
                var x = Avx.ConvertToVector256Double(Vector128.Create(scores.Slice(i, 4))) - offset;
                var exp = VerdictActivation.ExpNegative(x);
                // A normal float drops 29 significand bits. Within 8 double ULPs
                // of a halfway point, or for subnormals, use the scalar exp.
                const long halfUlp = 1L << 28;
                var low = exp.AsInt64() & Vector256.Create(2 * halfUlp - 1);
                var distance = Vector256.Abs(low - Vector256.Create(halfUlp));
                if (!Vector256.GreaterThanAll(distance, Vector256.Create(8L)) ||
                    !Vector256.GreaterThanAll(exp, Vector256.Create((double)BitConverter.Int32BitsToSingle(1 << 23))))
                    exp = Vector256.Create(Math.Exp(x[0]), Math.Exp(x[1]), Math.Exp(x[2]), Math.Exp(x[3]));
                var e = Avx.ConvertToVector128Single(exp);
                e.CopyTo(scores[i..]);
                sum = sum + e[0] + e[1] + e[2] + e[3];
            }
        }
        for (; i < n; i++) sum += scores[i] = (float)Math.Exp(scores[i] - max);
        var divisor = Vector256.Create(sum);
        i = 0;
        for (; i <= n - 4; i += 4)
            (Avx.ConvertToVector256Double(Vector128.Create(scores.Slice(i, 4))) / divisor).CopyTo(weights[i..]);
        for (; i < n; i++) weights[i] = scores[i] / sum;
    }

    // Each query holds four complete vectors. Reuse it over four keys and
    // reduce their SIMD lanes together, in the dispatcher's original order.
    // The final tile starts at most at n - 4, so its last vector ends at n * Width.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DotProducts(ReadOnlySpan<float> keys, ReadOnlySpan<float> queries, Span<float> scores, int n)
    {
        ref float key = ref MemoryMarshal.GetReference(keys);
        for (int row = 0; row < queries.Length / Width; row++)
        {
            var query = queries.Slice(row * Width, Width);
            var x0 = Vector256.Create(query);
            var x1 = Vector256.Create(query[8..]);
            var x2 = Vector256.Create(query[16..]);
            var x3 = Vector256.Create(query[24..]);
            for (int col = 0; col < n;)
            {
                col = Math.Min(col, n - 4);
                nuint k = (nuint)col * Width;
                var a = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k), x0, Vector256<float>.Zero);
                var b = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 32), x0, Vector256<float>.Zero);
                var c = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 64), x0, Vector256<float>.Zero);
                var d = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 96), x0, Vector256<float>.Zero);
                a = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 8), x1, a);
                b = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 40), x1, b);
                c = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 72), x1, c);
                d = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 104), x1, d);
                a = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 16), x2, a);
                b = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 48), x2, b);
                c = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 80), x2, c);
                d = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 112), x2, d);
                a = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 24), x3, a);
                b = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 56), x3, b);
                c = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 88), x3, c);
                d = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref key, k + 120), x3, d);
                var ab0 = Avx.UnpackLow(a, b);
                var ab1 = Avx.UnpackHigh(a, b);
                var cd0 = Avx.UnpackLow(c, d);
                var cd1 = Avx.UnpackHigh(c, d);
                var v0 = Avx.Shuffle(ab0, cd0, 0x44);
                var v1 = Avx.Shuffle(ab0, cd0, 0xee);
                var v2 = Avx.Shuffle(ab1, cd1, 0x44);
                var v3 = Avx.Shuffle(ab1, cd1, 0xee);
                var sum = Vector128<float>.Zero + v0.GetLower() + v1.GetLower() + v2.GetLower() + v3.GetLower()
                    + v0.GetUpper() + v1.GetUpper() + v2.GetUpper() + v3.GetUpper();
                sum.CopyTo(scores[(row * n + col)..]);
                col += 4;
            }
        }
    }

    // Each widened V vector feeds three queries, in the scalar key order.
    private static void ThreeRows(ReadOnlySpan<float> values, ReadOnlySpan<double> weights, int n, Span<float> dest)
    {
        // RunHeads provides n contiguous Width-wide values and three n-element
        // weight rows. The last vector starts at (n - 1) * Width + 28.
        ref float firstValue = ref MemoryMarshal.GetReference(values);
        ref double first = ref MemoryMarshal.GetReference(weights);
        ref double second = ref Unsafe.Add(ref first, n);
        ref double third = ref Unsafe.Add(ref second, n);
        for (int d = 0; d < Width; d += 16)
        {
            ref float data = ref Unsafe.Add(ref firstValue, d);
            Vector256<double> a0 = default, a1 = default, a2 = default, a3 = default;
            Vector256<double> b0 = default, b1 = default, b2 = default, b3 = default;
            Vector256<double> c0 = default, c1 = default, c2 = default, c3 = default;
            for (nuint j = 0; j < (nuint)n; j++)
            {
                var a = Vector256.Create(Unsafe.Add(ref first, j));
                var b = Vector256.Create(Unsafe.Add(ref second, j));
                var c = Vector256.Create(Unsafe.Add(ref third, j));
                var x = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref data, j * Width));
                a0 += a * x; b0 += b * x; c0 += c * x;
                x = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref data, j * Width + 4));
                a1 += a * x; b1 += b * x; c1 += c * x;
                x = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref data, j * Width + 8));
                a2 += a * x; b2 += b * x; c2 += c * x;
                x = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref data, j * Width + 12));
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
