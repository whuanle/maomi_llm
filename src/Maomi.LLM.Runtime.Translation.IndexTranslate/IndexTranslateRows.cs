using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

// Each row is one 128-wide head. Work across independent features so the
// order of all additions remains identical to the original scalar loops.
internal static class IndexTranslateRows
{
    internal static void Decay(CpuKernelDispatch cpu, Span<float> state, float decay)
    {
        if (state.Length != 128 * 128) throw new ArgumentException("Invalid recurrent state.");
        if (cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
        {
            var vectors = MemoryMarshal.Cast<float, Vector256<float>>(state);
            var scale = Vector256.Create(decay);
            for (int i = 0; i < vectors.Length; i++) vectors[i] *= scale;
            return;
        }
        for (int i = 0; i < state.Length; i++) state[i] *= decay;
    }

    internal static void Update(CpuKernelDispatch cpu, Span<float> state, ReadOnlySpan<float> key, ReadOnlySpan<float> delta)
    {
        if (state.Length != 128 * 128 || key.Length != 128 || delta.Length != 128 ||
            state.Overlaps(key) || state.Overlaps(delta)) throw new ArgumentException("Invalid recurrent update.");
        if (cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
        {
            var vectors = MemoryMarshal.Cast<float, Vector256<float>>(state);
            var values = MemoryMarshal.Cast<float, Vector256<float>>(delta);
            for (int j = 0; j < 128; j++)
            {
                var k = Vector256.Create(key[j]);
                var row = vectors.Slice(j * 16, 16);
                // Preserve the F32 rounding of the product before addition.
                for (int d = 0; d < 16; d++) row[d] = Avx.Add(row[d], Avx.Multiply(k, values[d]));
            }
            return;
        }
        for (int j = 0; j < 128; j++)
            for (int d = 0; d < 128; d++) state[j * 128 + d] += key[j] * delta[d];
    }

    // Two passes over the 64 KiB state. First decay and project K, then
    // update and project Q. Neither rounded FP32 product may be fused.
    internal static void Step(Span<float> state, ReadOnlySpan<float> q, ReadOnlySpan<float> k,
        ReadOnlySpan<float> v, float decay, float beta, Span<float> output)
    {
        Span<float> delta = stackalloc float[128];
        var lines = MemoryMarshal.Cast<float, Vector256<float>>(state);
        var scale = Vector256.Create(decay);
        for (int col = 0; col < 16; col += 2)
        {
            Vector256<double> a = default, b = default, c = default, e = default;
            for (int j = 0; j < 128; j++)
            {
                int offset = j * 16 + col;
                var x = lines[offset] *= scale;
                var y = lines[offset + 1] *= scale;
                var key = Vector256.Create(k[j]);
                Accumulate(key * x, key * y, ref a, ref b, ref c, ref e);
            }
            int d = col * 8;
            var factor = Vector256.Create(beta);
            ((Vector256.Create(v[d..]) - Narrow(a, b)) * factor).CopyTo(delta[d..]);
            ((Vector256.Create(v[(d + 8)..]) - Narrow(c, e)) * factor).CopyTo(delta[(d + 8)..]);
        }
        for (int col = 0; col < 16; col += 2)
        {
            int d = col * 8;
            var left = Vector256.Create(delta[d..]);
            var right = Vector256.Create(delta[(d + 8)..]);
            Vector256<double> a = default, b = default, c = default, e = default;
            for (int j = 0; j < 128; j++)
            {
                int offset = j * 16 + col;
                var key = Vector256.Create(k[j]);
                var x = lines[offset] = Avx.Add(lines[offset], Avx.Multiply(key, left));
                var y = lines[offset + 1] = Avx.Add(lines[offset + 1], Avx.Multiply(key, right));
                var query = Vector256.Create(q[j] * .08838834764831845f);
                Accumulate(query * x, query * y, ref a, ref b, ref c, ref e);
            }
            Narrow(a, b).CopyTo(output[d..]);
            Narrow(c, e).CopyTo(output[(d + 8)..]);
        }

        static Vector256<float> Narrow(Vector256<double> x, Vector256<double> y) =>
            Vector256.Create(Avx.ConvertToVector128Single(x), Avx.ConvertToVector128Single(y));

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static void Accumulate(Vector256<float> x, Vector256<float> y, ref Vector256<double> a,
            ref Vector256<double> b, ref Vector256<double> c, ref Vector256<double> e)
        {
            a += Avx.ConvertToVector256Double(x.GetLower());
            b += Avx.ConvertToVector256Double(x.GetUpper());
            c += Avx.ConvertToVector256Double(y.GetLower());
            e += Avx.ConvertToVector256Double(y.GetUpper());
        }
    }

    // Apply two sets of FP64 weights to the same source rows, loading and
    // widening each block only once. The caller uses disjoint output heads.
    internal static void ReducePair(ReadOnlySpan<float> left, ReadOnlySpan<float> right,
        ReadOnlySpan<float> values, Span<float> first, Span<float> second)
    {
        if (left.Length is < 1 or > 128 || left.Length != right.Length || values.Length < left.Length * 128 ||
            first.Length != 128 || second.Length != 128 || first.Overlaps(second) ||
            values.Overlaps(first) || values.Overlaps(second) || left.Overlaps(first) || left.Overlaps(second) ||
            right.Overlaps(first) || right.Overlaps(second))
            throw new ArgumentException("Invalid paired head reduction.");
        var src = MemoryMarshal.Cast<float, Vector128<float>>(values);
        for (int d = 0; d < 32; d += 4)
        {
            Vector256<double> a = default, b = default, c = default, e = default;
            Vector256<double> f = default, g = default, h = default, k = default;
            for (int j = 0; j < left.Length; j++)
            {
                var x = Vector256.Create((double)left[j]);
                var y = Vector256.Create((double)right[j]);
                int at = j * 32 + d;
                var v = Avx.ConvertToVector256Double(src[at]);
                a += x * v;
                f += y * v;
                v = Avx.ConvertToVector256Double(src[at + 1]);
                b += x * v;
                g += y * v;
                v = Avx.ConvertToVector256Double(src[at + 2]);
                c += x * v;
                h += y * v;
                v = Avx.ConvertToVector256Double(src[at + 3]);
                e += x * v;
                k += y * v;
            }
            int offset = d * 4;
            Avx.ConvertToVector128Single(a).CopyTo(first[offset..]);
            Avx.ConvertToVector128Single(b).CopyTo(first[(offset + 4)..]);
            Avx.ConvertToVector128Single(c).CopyTo(first[(offset + 8)..]);
            Avx.ConvertToVector128Single(e).CopyTo(first[(offset + 12)..]);
            Avx.ConvertToVector128Single(f).CopyTo(second[offset..]);
            Avx.ConvertToVector128Single(g).CopyTo(second[(offset + 4)..]);
            Avx.ConvertToVector128Single(h).CopyTo(second[(offset + 8)..]);
            Avx.ConvertToVector128Single(k).CopyTo(second[(offset + 12)..]);
        }
    }

    internal static void Reduce(CpuKernelDispatch cpu, ReadOnlySpan<float> weights, ReadOnlySpan<float> values,
        Span<float> output, bool floatProduct = false)
    {
        const int width = 128;
        if (weights.Length is < 1 or > width || values.Length < weights.Length * width || output.Length != width ||
            output.Overlaps(weights) || output.Overlaps(values))
            throw new ArgumentException("Invalid IndexTranslate head reduction.");

        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported)
        {
            for (int d = 0; d < width; d++)
            {
                double sum = 0;
                for (int j = 0; j < weights.Length; j++)
                {
                    float value = values[j * width + d];
                    sum += floatProduct ? weights[j] * value : (double)weights[j] * value;
                }
                output[d] = (float)sum;
            }
            return;
        }

        for (int d = 0; d < width; d += 16)
        {
            Vector256<double> a = default, b = default, c = default, e = default;
            if (floatProduct)
            {
                // Incremental recurrence rounds each product before accumulation.
                for (int j = 0; j < weights.Length; j++)
                {
                    var w = Vector256.Create(weights[j]);
                    var row = values.Slice(j * width + d, 16);
                    var lo = w * Vector256.Create(row[..8]);
                    var hi = w * Vector256.Create(row[8..]);
                    a += Avx.ConvertToVector256Double(lo.GetLower());
                    b += Avx.ConvertToVector256Double(lo.GetUpper());
                    c += Avx.ConvertToVector256Double(hi.GetLower());
                    e += Avx.ConvertToVector256Double(hi.GetUpper());
                }
            }
            else
            {
                for (int j = 0; j < weights.Length; j++)
                {
                    var w = Vector256.Create((double)weights[j]);
                    var row = values.Slice(j * width + d, 16);
                    a += w * Avx.ConvertToVector256Double(Vector128.Create(row[..4]));
                    b += w * Avx.ConvertToVector256Double(Vector128.Create(row[4..8]));
                    c += w * Avx.ConvertToVector256Double(Vector128.Create(row[8..12]));
                    e += w * Avx.ConvertToVector256Double(Vector128.Create(row[12..]));
                }
            }
            Avx.ConvertToVector128Single(a).CopyTo(output[d..]);
            Avx.ConvertToVector128Single(b).CopyTo(output[(d + 4)..]);
            Avx.ConvertToVector128Single(c).CopyTo(output[(d + 8)..]);
            Avx.ConvertToVector128Single(e).CopyTo(output[(d + 12)..]);
        }
    }
}
