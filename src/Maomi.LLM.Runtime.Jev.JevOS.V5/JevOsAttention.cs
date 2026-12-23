using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

// Each group of eight query heads uses the same K/V head. Four queries at
// the same position share their causal limit and can reuse every K/V load.
internal static class JevOsAttention
{
    private const int Width = JevOsProfile.HeadWidth;
    private const int Group = 4;
    private const int Blocks = JevOsProfile.Heads / Group;
    internal const int RowsPerBlock = 32;

    internal static int BlockCount(int queries) => ((queries + RowsPerBlock - 1) / RowsPerBlock) * Blocks;

    [SkipLocalsInit]
    internal static void RunBlock(ReadOnlySpan<float> query, ReadOnlySpan<float> keys, ReadOnlySpan<float> values,
        Span<float> output, int queries, int total, int block, CancellationToken ct)
    {
        if (queries < 8 || total < queries || total > JevOsRuntime.MaximumPromptTokens ||
            query.Length != queries * JevOsProfile.Heads * Width || output.Length != query.Length ||
            keys.Length != total * JevOsProfile.KvHeads * Width || values.Length != keys.Length ||
            (uint)block >= (uint)BlockCount(queries))
            throw new ArgumentException("Invalid JevOS attention block.");

        // Schedule the longest causal rows first.
        int end = queries - block / Blocks * RowsPerBlock;
        int firstHead = block % Blocks * Group;
        int kv = firstHead / (JevOsProfile.Heads / JevOsProfile.KvHeads);
        keys = keys.Slice(kv * total * Width, total * Width);
        values = values.Slice(kv * total * Width, total * Width);
        Span<double> rows = stackalloc double[Group * Width];
        Span<double> weights = stackalloc double[Group * total];
        Span<double> denominators = stackalloc double[Group];
        double scale = 1 / MathF.Sqrt(Width);
        for (int i = Math.Max(0, end - RowsPerBlock); i < end; i++)
        {
            ct.ThrowIfCancellationRequested();
            int count = total - queries + i + 1;
            int offset = (firstHead * queries + i) * Width;
            for (int h = 0; h < Group; h++)
            {
                var src = query.Slice(offset + h * queries * Width, Width);
                var target = rows.Slice(h * Width, Width);
                for (int d = 0; d < Width; d += 4)
                    Avx.ConvertToVector256Double(Vector128.Create(src[d..])).CopyTo(target[d..]);
            }

            // Keys are transposed in panels of four. Recompute four dots
            // in the last tile when the packed length isn't divisible by eight.
            int packed = Math.Min((count + 7) & ~7, total & ~3);
            for (int j = 0; j < packed; j += 8)
            {
                j = Math.Min(j, packed - 8);
                Multiply(rows, Width, keys[(j * Width)..], 4, 4 * Width, Width, weights[j..], total);
            }
            for (int h = 0; h < Group; h++)
            {
                var line = weights.Slice(h * total, count);
                // The last one to three keys were never transposed.
                for (int j = packed; j < count; j++)
                {
                    var key = keys.Slice(j * Width, Width);
                    double dot = 0;
                    for (int d = 0; d < Width; d++) dot += rows[h * Width + d] * key[d];
                    line[j] = dot;
                }

                denominators[h] = Normalize(line, scale);
            }
            // V is row-major. Reuse the query scratch for the weighted sums.
            for (int d = 0; d < Width; d += 8)
                Multiply(weights, total, values[d..], Width, 4, count, rows[d..], Width);
            for (int h = 0; h < Group; h++)
            {
                var dst = output.Slice(offset + h * queries * Width, Width);
                var sums = rows.Slice(h * Width, Width);
                var divisor = Vector256.Create(denominators[h]);
                for (int d = 0; d < Width; d += 4)
                    Avx.ConvertToVector128Single(Vector256.Create(sums[d..]) / divisor).CopyTo(dst[d..]);
            }
        }
    }

    // Preserve the scalar FP32 rounding and the key order of the FP64 sum.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static double Normalize(Span<double> line, double scale)
    {
        var maxima = Vector256.Create(double.NegativeInfinity);
        int i = 0;
        for (; i <= line.Length - 4; i += 4)
        {
            var scores = Vector256.Create(line.Slice(i, 4)) * scale;
            scores.CopyTo(line[i..]);
            maxima = Avx.Max(maxima, scores);
        }
        var half = Sse2.Max(maxima.GetLower(), maxima.GetUpper());
        double max = Math.Max(half[0], half[1]);
        for (; i < line.Length; i++) max = Math.Max(max, line[i] *= scale);
        double sum = 0;
        var peak = Vector256.Create(max);
        i = 0;
        for (; i <= line.Length - 4; i += 4)
        {
            var x = Vector256.Create(line.Slice(i, 4)) - peak;
            var exp = JevOsProjection.ExpNegative(x);
            // Near a float midpoint or underflow, use the reference math.
            const long midpoint = 1L << 28;
            var residual = exp.AsInt64() & Vector256.Create(2 * midpoint - 1);
            var distance = Vector256.Abs(residual - Vector256.Create(midpoint));
            if (!Vector256.GreaterThanAll(distance, Vector256.Create(8L)) ||
                !Vector256.GreaterThanAll(exp, Vector256.Create((double)BitConverter.Int32BitsToSingle(1 << 23))))
                exp = Vector256.Create(Math.Exp(x[0]), Math.Exp(x[1]), Math.Exp(x[2]), Math.Exp(x[3]));
            var rounded = Avx.ConvertToVector128Single(exp);
            Avx.ConvertToVector256Double(rounded).CopyTo(line[i..]);
            sum = sum + rounded[0] + rounded[1] + rounded[2] + rounded[3];
        }
        for (; i < line.Length; i++) sum += line[i] = (float)Math.Exp(line[i] - max);
        return sum;
    }

    // Both Q and the rounded softmax weights are widened FP32 numbers.
    // Their products with K or V fit exactly in FP64, so FMA preserves
    // the old dimension/key accumulation order and the same rounding.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Multiply(ReadOnlySpan<double> left, int pitch, ReadOnlySpan<float> right,
        int step, int second, int length, Span<double> result, int stride)
    {
        ref double x = ref MemoryMarshal.GetReference(left);
        ref float y = ref MemoryMarshal.GetReference(right);
        Vector256<double> a0 = default, a1 = default, b0 = default, b1 = default;
        Vector256<double> c0 = default, c1 = default, d0 = default, d1 = default;
        for (int i = 0, j = 0; i < length; i++, j += step)
        {
            var lo = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref y, (nuint)j));
            var hi = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref y, (nuint)(j + second)));
            var a = Vector256.Create(Unsafe.Add(ref x, i));
            var b = Vector256.Create(Unsafe.Add(ref x, i + pitch));
            var c = Vector256.Create(Unsafe.Add(ref x, i + 2 * pitch));
            var d = Vector256.Create(Unsafe.Add(ref x, i + 3 * pitch));
            a0 = Fma.MultiplyAdd(a, lo, a0);
            a1 = Fma.MultiplyAdd(a, hi, a1);
            b0 = Fma.MultiplyAdd(b, lo, b0);
            b1 = Fma.MultiplyAdd(b, hi, b1);
            c0 = Fma.MultiplyAdd(c, lo, c0);
            c1 = Fma.MultiplyAdd(c, hi, c1);
            d0 = Fma.MultiplyAdd(d, lo, d0);
            d1 = Fma.MultiplyAdd(d, hi, d1);
        }
        a0.CopyTo(result);
        a1.CopyTo(result[4..]);
        b0.CopyTo(result[stride..]);
        b1.CopyTo(result[(stride + 4)..]);
        c0.CopyTo(result[(2 * stride)..]);
        c1.CopyTo(result[(2 * stride + 4)..]);
        d0.CopyTo(result[(3 * stride)..]);
        d1.CopyTo(result[(3 * stride + 4)..]);
    }
}
