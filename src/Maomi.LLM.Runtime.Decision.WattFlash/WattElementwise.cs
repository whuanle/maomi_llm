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
        ReadOnlySpan<float> residual = default)
    {
        const int width = 384;
        Finite(gamma, ct);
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
