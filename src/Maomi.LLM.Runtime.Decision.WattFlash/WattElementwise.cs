using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Decision.WattFlash;

internal static class WattElementwise
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Finite(ReadOnlySpan<float> input, CancellationToken ct)
    {
        if (input.Length % 8 != 0) throw new ArgumentException("Watt values require complete vectors.");
        ref float data = ref MemoryMarshal.GetReference(input);
        // Positive IEEE-754 bit patterns sort above max-finite for both NaN
        // and infinity. Reduce several vectors before testing all eight lanes.
        var mask = Vector256.Create(int.MaxValue);
        var limit = Vector256.Create(BitConverter.SingleToInt32Bits(float.MaxValue));
        for (int start = 0; start < input.Length; start += 512)
        {
            ct.ThrowIfCancellationRequested();
            int end = Math.Min(input.Length, start + 512);
            var a = Vector256<int>.Zero;
            var b = Vector256<int>.Zero;
            int i = start;
            for (; i <= end - 16; i += 16)
            {
                a = Vector256.Max(a, Vector256.LoadUnsafe(ref data, (nuint)i).AsInt32() & mask);
                b = Vector256.Max(b, Vector256.LoadUnsafe(ref data, (nuint)(i + 8)).AsInt32() & mask);
            }
            if (i < end) a = Vector256.Max(a, Vector256.LoadUnsafe(ref data, (nuint)i).AsInt32() & mask);
            if (Vector256.GreaterThanAny(Vector256.Max(a, b), limit))
                throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite model computation.", "weights");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Norm(Span<float> input, Span<float> output, ReadOnlySpan<float> gamma, CancellationToken ct,
        ReadOnlySpan<float> residual = default, bool fp32 = false)
    {
        const int width = 384;
        Finite(gamma, ct);
        if (fp32)
        {
            NormFloat(input, output, gamma, residual, ct);
            return;
        }
        // Interleave independent rows while retaining the exact double-precision
        // sum and variance order within each row, including the short final group.
        int rows = input.Length / width;
        Span<double> means = stackalloc double[4];
        Span<double> scales = stackalloc double[4];
        for (int start = 0; start < rows; start += 4)
        {
            ct.ThrowIfCancellationRequested();
            // Read residuals before reusing their storage for the next
            // layer's normalized input. Keep the residual stream in FP32.
            int count = Math.Min(4, rows - start);
            if (!residual.IsEmpty)
            {
                var group = input.Slice(start * width, count * width);
                var add = residual.Slice(start * width, count * width);
                for (int i = 0; i < group.Length; i += 8)
                    (Vector256.Create(group.Slice(i, 8)) + Vector256.Create(add.Slice(i, 8))).CopyTo(group[i..]);
            }
            var a = input.Slice(start * width, width);
            var b = input.Slice(Math.Min(start + 1, rows - 1) * width, width);
            var c = input.Slice(Math.Min(start + 2, rows - 1) * width, width);
            var d = input.Slice(Math.Min(start + 3, rows - 1) * width, width);
            double sa = 0, sb = 0, sc = 0, sd = 0;
            for (int i = 0; i < width; i++)
            {
                sa += a[i]; sb += b[i]; sc += c[i]; sd += d[i];
            }
            sa /= width; sb /= width; sc /= width; sd /= width;
            means[0] = sa; means[1] = sb; means[2] = sc; means[3] = sd;
            double va = 0, vb = 0, vc = 0, vd = 0;
            for (int i = 0; i < width; i++)
            {
                double da = a[i] - sa, db = b[i] - sb, dc = c[i] - sc, dd = d[i] - sd;
                va += da * da; vb += db * db; vc += dc * dc; vd += dd * dd;
            }
            scales[0] = Math.Sqrt(va / width + 1e-5f);
            scales[1] = Math.Sqrt(vb / width + 1e-5f);
            scales[2] = Math.Sqrt(vc / width + 1e-5f);
            scales[3] = Math.Sqrt(vd / width + 1e-5f);
            for (int lane = 0; lane < count; lane++)
            {
                int offset = (start + lane) * width;
                var row = input.Slice(offset, width);
                var denominator = Vector256.Create(scales[lane]);
                var center = Vector256.Create(means[lane]);
                for (int i = 0; i < width; i += 4)
                {
                    var value = Avx.ConvertToVector256Double(Vector128.Create(row.Slice(i, 4)));
                    var weight = Avx.ConvertToVector256Double(Vector128.Create(gamma.Slice(i, 4)));
                    var result = (value - center) / denominator * weight + Vector256<double>.Zero;
                    Avx.ConvertToVector128Single(result).CopyTo(output[(offset + i)..]);
                }
            }
        }
        Finite(output, ct);
    }

    // In FP32 mode accumulate each row in SIMD lanes. Finish reading the
    // residual before writing normalized output, since those spans can alias.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NormFloat(Span<float> input, Span<float> output, ReadOnlySpan<float> gamma,
        ReadOnlySpan<float> residual, CancellationToken ct)
    {
        const int width = 384;
        for (int start = 0; start < input.Length; start += width)
        {
            ct.ThrowIfCancellationRequested();
            var row = input.Slice(start, width);
            var sum = Vector256<float>.Zero;
            if (residual.IsEmpty)
            {
                for (int i = 0; i < width; i += 8)
                    sum += Vector256.Create(row[i..]);
            }
            else
            {
                var add = residual.Slice(start, width);
                for (int i = 0; i < width; i += 8)
                {
                    var value = Vector256.Create(row[i..]) + Vector256.Create(add[i..]);
                    value.CopyTo(row[i..]);
                    sum += value;
                }
            }
            var mean = Vector256.Create(Vector256.Sum(sum) / width);
            var variance = Vector256<float>.Zero;
            for (int i = 0; i < width; i += 8)
            {
                var centered = Vector256.Create(row[i..]) - mean;
                variance = Fma.MultiplyAdd(centered, centered, variance);
            }
            float squaredDeviation = Vector256.Sum(variance);
            if (!float.IsFinite(squaredDeviation))
            {
                // A finite row can overflow FP32 accumulation. Reuse the
                // strict reduction on the already-updated residual stream.
                Norm(row, output.Slice(start, width), gamma, ct);
                continue;
            }
            float scale = 1f / MathF.Sqrt(squaredDeviation / width + 1e-5f);
            for (int i = 0; i < width; i += 8)
            {
                var centered = Vector256.Create(row[i..]) - mean;
                (centered * scale * Vector256.Create(gamma[i..])).CopyTo(output[(start + i)..]);
            }
        }
        Finite(output, ct);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void GeluFloat(Span<float> row)
    {
        for (int i = 0; i < row.Length; i += 8)
        {
            var x = Vector256.Create(row[i..]);
            var z = Vector256.Abs(x) * 0.70710678f;
            var t = Vector256<float>.One / Fma.MultiplyAdd(z, Vector256.Create(.3275911f), Vector256<float>.One);
            var poly = Fma.MultiplyAdd(Vector256.Create(1.061405429f), t, Vector256.Create(-1.453152027f));
            poly = Fma.MultiplyAdd(poly, t, Vector256.Create(1.421413741f));
            poly = Fma.MultiplyAdd(poly, t, Vector256.Create(-.284496736f));
            poly = Fma.MultiplyAdd(poly, t, Vector256.Create(.254829592f));
            var erfc = poly * t * ExpFloat(-z * z);
            var tail = Avx.BlendVariable(Vector256.Create(2f) - erfc, erfc, x);
            (x * .5f * tail).CopyTo(row[i..]);
        }
    }

    // Match TransformerKernels.GeluErf coefficients and round only the final result.
    // Select zero explicitly for signed zero and keep negative underflow in the tail.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Gelu(Span<float> row)
    {
        for (int i = 0; i < row.Length; i += 4)
        {
            var x = Avx.ConvertToVector256Double(Vector128.Create(row.Slice(i, 4)));
            var z = Vector256.Abs(x) / Math.Sqrt(2);
            var t = Vector256.Create(1d) / (Vector256.Create(1d) + .3275911 * z);
            var exponent = -z * z;
            var exp = ExpNegative(exponent);
            var erfc = (((((1.061405429 * t - Vector256.Create(1.453152027)) * t) + Vector256.Create(1.421413741)) * t
                - Vector256.Create(.284496736)) * t + Vector256.Create(.254829592)) * t * exp;
            var tail = Avx.BlendVariable(Vector256.Create(2d) - erfc, erfc, x);
            var gelu = Avx.ConvertToVector128Single(Vector256.ConditionalSelect(
                Vector256.Equals(x, Vector256<double>.Zero), Vector256<double>.Zero, x * .5 * tail));
            gelu.CopyTo(row[i..]);
        }
    }

    // Model FP32 policy only. Reduce nonpositive inputs to +/- ln(2)/2
    // and build 2^k from the normal FP32 exponent. Mask underflow to zero.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<float> ExpFloat(Vector256<float> x)
    {
        // Preserve NaNs for the final finite check instead of masking
        // invalid scores as underflow. Negative infinity maps to zero.
        var k = Avx.RoundToNearestInteger(x * 1.44269504f);
        var r = Fma.MultiplyAddNegated(k, Vector256.Create(.693359375f), x);
        r = Fma.MultiplyAddNegated(k, Vector256.Create(-.00021219444f), r);
        var bits = Avx2.ShiftLeftLogical(Avx.ConvertToVector256Int32(k) + Vector256.Create(127), 23);
        var poly = Vector256.Create(1f / 720);
        poly = Fma.MultiplyAdd(poly, r, Vector256.Create(1f / 120));
        poly = Fma.MultiplyAdd(poly, r, Vector256.Create(1f / 24));
        poly = Fma.MultiplyAdd(poly, r, Vector256.Create(1f / 6));
        poly = Fma.MultiplyAdd(poly, r, Vector256.Create(0.5f));
        poly = Fma.MultiplyAdd(poly, r, Vector256<float>.One);
        poly = Fma.MultiplyAdd(poly, r, Vector256<float>.One);
        return Vector256.AndNot(poly * bits.AsSingle(), Vector256.LessThan(k, Vector256.Create(-126f)));
    }

    // Reduce x = k * ln(2) + r to |r| <= ln(2)/2. The degree-13
    // Taylor remainder on this interval is below 6e-18.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector256<double> ExpNegative(Vector256<double> x)
    {
        if (!Fma.IsSupported || !Vector256.GreaterThanAll(x, Vector256.Create(-700d)))
            return Vector256.Create(Math.Exp(x[0]), Math.Exp(x[1]), Math.Exp(x[2]), Math.Exp(x[3]));
        var k = Avx.RoundToNearestInteger(x * 1.4426950408889634);
        var r = Fma.MultiplyAddNegated(k, Vector256.Create(0.6931471805599453), x);
        r = Fma.MultiplyAddNegated(k, Vector256.Create(2.3190468138462996e-17), r);
        var scale = Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int64(Avx.ConvertToVector128Int32(k))
            + Vector256.Create(1023L), 52).AsDouble();
        var square = r * r;
        var even = Vector256.Create(1d / 479001600);
        var odd = Vector256.Create(1d / 6227020800);
        even = Fma.MultiplyAdd(even, square, Vector256.Create(1d / 3628800));
        odd = Fma.MultiplyAdd(odd, square, Vector256.Create(1d / 39916800));
        even = Fma.MultiplyAdd(even, square, Vector256.Create(1d / 40320));
        odd = Fma.MultiplyAdd(odd, square, Vector256.Create(1d / 362880));
        even = Fma.MultiplyAdd(even, square, Vector256.Create(1d / 720));
        odd = Fma.MultiplyAdd(odd, square, Vector256.Create(1d / 5040));
        even = Fma.MultiplyAdd(even, square, Vector256.Create(1d / 24));
        odd = Fma.MultiplyAdd(odd, square, Vector256.Create(1d / 120));
        even = Fma.MultiplyAdd(even, square, Vector256.Create(0.5));
        odd = Fma.MultiplyAdd(odd, square, Vector256.Create(1d / 6));
        even = Fma.MultiplyAdd(even, square, Vector256<double>.One);
        odd = Fma.MultiplyAdd(odd, square, Vector256<double>.One);
        return Fma.MultiplyAdd(odd, r, even) * scale;
    }
}
