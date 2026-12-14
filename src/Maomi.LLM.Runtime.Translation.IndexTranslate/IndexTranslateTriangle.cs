using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

// One causal chunk, no prefix state. Keep both sets of dot products in
// dimension order. The keys themselves are still needed by the state update.
internal static class IndexTranslateTriangle
{
    private const int C = 64, D = 128;

    internal static void Compute(ReadOnlySpan<float> q, ReadOnlySpan<float> k, ReadOnlySpan<float> kb,
        ReadOnlySpan<float> g, Span<float> matrix, Span<float> attention, Span<float> scratch, int length)
    {
        // Reuse the old V tile for groups of four keys. Pad only the final
        // group. No padded score or diagonal entry enters the lower triangle.
        var packed = MemoryMarshal.Cast<float, Vector128<float>>(scratch);
        for (int j = 0; j < length; j += 4)
        {
            var block = packed.Slice(j / 4 * D, D);
            var keys = k[(j * D)..];
            for (int d = 0; d < D; d++)
                block[d] = Vector128.Create(keys[d], j + 1 < length ? keys[D + d] : 0,
                    j + 2 < length ? keys[2 * D + d] : 0, j + 3 < length ? keys[3 * D + d] : 0);
        }

        Span<float> lower = stackalloc float[C], logits = stackalloc float[C];
        for (int i = 0; i < length; i++)
        {
            var x = kb.Slice(i * D, D);
            var y = q.Slice(i * D, D);
            int j = 0;
            for (; j + 4 <= i; j += 8)
            {
                var block = packed.Slice(j / 4 * D, 2 * D);
                Vector256<double> a = default, b = default, c = default, e = default;
                for (int d = 0; d < D; d++)
                {
                    var k0 = Avx.ConvertToVector256Double(block[d]);
                    var k1 = Avx.ConvertToVector256Double(block[D + d]);
                    var u = Vector256.Create((double)x[d]);
                    var v = Vector256.Create((double)y[d]);
                    a += k0 * u;
                    b += k1 * u;
                    c += k0 * v;
                    e += k1 * v;
                }
                Avx.ConvertToVector128Single(a).CopyTo(lower[j..]);
                Avx.ConvertToVector128Single(b).CopyTo(lower[(j + 4)..]);
                Avx.ConvertToVector128Single(c).CopyTo(logits[j..]);
                Avx.ConvertToVector128Single(e).CopyTo(logits[(j + 4)..]);
            }
            if (j <= i)
            {
                var block = packed.Slice(j / 4 * D, D);
                Vector256<double> a = default, b = default;
                for (int d = 0; d < D; d++)
                {
                    var key = Avx.ConvertToVector256Double(block[d]);
                    a += key * (double)x[d];
                    b += key * (double)y[d];
                }
                Avx.ConvertToVector128Single(a).CopyTo(lower[j..]);
                Avx.ConvertToVector128Single(b).CopyTo(logits[j..]);
            }
            for (j = 0; j <= i; j++)
            {
                float factor = MathF.Exp(g[i] - g[j]);
                if (j < i) matrix[i * C + j] = -lower[j] * factor;
                attention[i * C + j] = logits[j] * factor;
            }
        }
    }

    // Preserve the original row until every column has read it. Products are rounded
    // to FP32 before the independent FP64 sums, just like the scalar path.
    internal static void Transform(Span<float> matrix, ReadOnlySpan<float> copy, int i)
    {
        var row = matrix.Slice(i * C, C);
        for (int j = 0; j < i; j += 8)
        {
            Vector256<double> a = default, b = default;
            for (int t = 0; t < i; t++)
            {
                var p = Vector256.Create(copy[t]) * Vector256.Create(matrix.Slice(t * C + j, 8));
                a += Avx.ConvertToVector256Double(p.GetLower());
                b += Avx.ConvertToVector256Double(p.GetUpper());
            }
            var sum = Vector256.Create(Avx.ConvertToVector128Single(a), Avx.ConvertToVector128Single(b));
            var result = Vector256.Create(copy.Slice(j, 8)) + sum;
            if (j + 8 <= i) result.CopyTo(row[j..]);
            else for (int lane = 0; j + lane < i; lane++) row[j + lane] = result[lane];
        }
    }
}
