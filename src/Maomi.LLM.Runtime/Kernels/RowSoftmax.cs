using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Kernels;

/// <summary>Row normalization shared by full Softmax and streaming Top1 projection.</summary>
internal static class RowSoftmax
{
    // The caller validates the tensor extents, non-overlap and AVX2 policy.
    internal static void Normalize(ReadOnlySpan<float> x, Span<float> y, int columns, CancellationToken ct)
    {
        TensorOps.RequireFinite(x, ct);
        for (int offset = 0; offset < x.Length; offset += columns)
        {
            ct.ThrowIfCancellationRequested();
            var row = x.Slice(offset, columns);
            float max = Maximum(row, true, ct);
            double sum = Sum(row, max, true, ct);
            var peak = Vector256.Create((double)max);
            var scale = Vector256.Create(sum);
            int j = 0;
            for (; j <= columns - 4; j += 4)
            {
                if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                var values = Vector256.Exp(
                    Avx.ConvertToVector256Double(Vector128.Create(row.Slice(j, 4))) - peak) / scale;
                Avx.ConvertToVector128Single(values).CopyTo(y[(offset + j)..]);
            }
            for (; j < columns; j++) y[offset + j] = (float)(Math.Exp(row[j] - max) / sum);
        }
        ct.ThrowIfCancellationRequested();
    }

    // Widen before subtracting to keep the tails and close ties in double precision.
    internal static double Sum(ReadOnlySpan<float> row, double max, bool vectorize, CancellationToken ct)
    {
        int j = 0;
        double sum = 0;
        if (vectorize)
        {
            var peak = Vector256.Create(max);
            var totals = Vector256<double>.Zero;
            for (; j <= row.Length - 4; j += 4)
            {
                if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                var x = Avx.ConvertToVector256Double(Vector128.Create(row.Slice(j, 4)));
                totals += Vector256.Exp(x - peak);
            }
            sum = Vector256.Sum(totals);
        }
        for (; j < row.Length; j++)
        {
            if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
            sum += Math.Exp(row[j] - max);
        }
        return sum;
    }

    internal static double SumFast(ReadOnlySpan<float> row, float max, CancellationToken ct)
    {
        int i = 0;
        var totals = Vector256<double>.Zero;
        var peak = Vector256.Create(max);
        for (; i <= row.Length - 8; i += 8)
        {
            if ((i & 2047) == 0) ct.ThrowIfCancellationRequested();
            var values = Vector256.Exp(Vector256.Create(row.Slice(i, 8)) - peak);
            totals += Vector256.WidenLower(values) + Vector256.WidenUpper(values);
        }
        double sum = Vector256.Sum(totals);
        for (; i < row.Length; i++)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            sum += MathF.Exp(row[i] - max);
        }
        return sum;
    }

    internal static float Maximum(ReadOnlySpan<float> row, bool vectorize, CancellationToken ct)
    {
        float max = float.NegativeInfinity;
        int i = 0;
        if (vectorize && Avx.IsSupported && row.Length >= 8)
        {
            var values = Vector256.Create(max);
            var bound = Vector256.Create(float.MaxValue);
            for (; i <= row.Length - 8; i += 8)
            {
                if ((i & 2047) == 0) ct.ThrowIfCancellationRequested();
                var next = Vector256.Create(row.Slice(i, 8));
                if (!Vector256.LessThanOrEqualAll(Vector256.Abs(next), bound))
                    throw new InvalidDataException("Nonfinite linear output.");
                values = Avx.Max(values, next);
            }
            for (int j = 0; j < 8; j++) max = MathF.Max(max, values[j]);
        }
        for (; i < row.Length; i++)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            if (!float.IsFinite(row[i])) throw new InvalidDataException("Nonfinite linear output.");
            max = MathF.Max(max, row[i]);
        }
        return max;
    }
}
