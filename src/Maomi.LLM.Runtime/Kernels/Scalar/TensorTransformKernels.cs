using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Kernels.Scalar;

// Generic bounded-rank tensor primitives. Shape validation precedes writes; output must not alias inputs or attributes.
public enum TensorBinaryOperation { Add, Sub, Mul, Div, Pow }
public enum TensorUnaryOperation { Relu, Sigmoid, Sqrt, HardSigmoid, Clip, Erf }
public static class TensorTransformKernels
{
    public static int Count(ReadOnlySpan<int> shape)
    {
        if (shape.Length > 5) throw new ArgumentException("Tensor rank exceeds the supported bound of five.");
        long n = 1; foreach (int d in shape) { ArgumentOutOfRangeException.ThrowIfNegative(d); n = checked(n * d); }
        return checked((int)n);
    }
    public static int Axis(int axis, int rank) { if (axis < 0) axis += rank; if ((uint)axis >= (uint)rank) throw new ArgumentException("Invalid axis."); return axis; }
    internal static void Validate(ReadOnlySpan<float> x, ReadOnlySpan<int> s, Span<float> y, ReadOnlySpan<int> t)
    { if (x.Length != Count(s) || y.Length != Count(t)) throw new ArgumentException("Tensor length mismatch."); TensorOps.RequireDistinct(x, y); Distinct(s,y); Distinct(t,y); }
    internal static void ValidateInPlace(ReadOnlySpan<float> x, ReadOnlySpan<int> s, Span<float> y, ReadOnlySpan<int> t)
    { if (x.Length != Count(s) || y.Length != Count(t)) throw new ArgumentException("Tensor length mismatch."); TensorOps.RequireSameOrDistinct(x, y); Distinct(s,y); Distinct(t,y); }
    internal static void Distinct(ReadOnlySpan<int> values, Span<float> output) => RequireDistinctMetadata(values,output);
    internal static void Distinct(ReadOnlySpan<long> values, Span<float> output) => RequireDistinctMetadata(values,output);
    private static void RequireDistinctMetadata<T>(ReadOnlySpan<T> values,Span<float> output) where T : unmanaged
    {
        if(values.IsEmpty || output.IsEmpty) return;
        // Bound both casts: a caller-owned span may have an Int32 element length but a byte length above Int32.MaxValue.
        // These are address-only comparisons; no inactive storage is read.
        const int chunkElements=65536;
        for(int i=0;i<values.Length;) {
            int n=Math.Min(chunkElements,values.Length-i);
            var metadata=MemoryMarshal.AsBytes(values.Slice(i,n));
            for(int j=0;j<output.Length;) {
                int m=Math.Min(chunkElements,output.Length-j);
                if(metadata.Overlaps(MemoryMarshal.AsBytes(output.Slice(j,m)))) throw new ArgumentException("Shape/attribute aliases output.");
                j=checked(j+m);
            }
            i=checked(i+n);
        }
    }
    internal static void Strides(ReadOnlySpan<int> s, Span<int> strides)
    { int stride = 1; for (int i = s.Length - 1; i >= 0; i--) { strides[i] = stride; stride = checked(stride * s[i]); } }
    private static int BroadcastIndex(int index, ReadOnlySpan<int> source, ReadOnlySpan<int> target)
    {
        int result = 0, stride = 1;
        for (int a = target.Length - 1, b = source.Length - 1; a >= 0; a--, b--)
        { int c = index % target[a]; index /= target[a]; if (b >= 0) { if (source[b] != 1) result += c * stride; stride *= source[b]; } }
        return result;
    }
    internal static void RequireBroadcast(ReadOnlySpan<int> source, ReadOnlySpan<int> target)
    {
        Count(source); Count(target); if (source.Length > target.Length) throw new ArgumentException("Broadcast rank mismatch.");
        for (int i = 1; i <= source.Length; i++) if (source[^i] != 1 && source[^i] != target[^i]) throw new ArgumentException("Broadcast dimension mismatch.");
    }
    private static void RequireBroadcastResult(ReadOnlySpan<int> a, ReadOnlySpan<int> b, ReadOnlySpan<int> result)
    {
        if (result.Length != Math.Max(a.Length,b.Length)) throw new ArgumentException("Broadcast output rank.");
        for (int i=1;i<=result.Length;i++) { int x=i<=a.Length?a[^i]:1,z=i<=b.Length?b[^i]:1; int d=x==z?x:x==1?z:z==1?x:throw new ArgumentException("Broadcast dimensions."); if(result[^i]!=d) throw new ArgumentException("Broadcast output shape."); }
    }
    public static void Binary(ReadOnlySpan<float> a, ReadOnlySpan<int> sa, ReadOnlySpan<float> b, ReadOnlySpan<int> sb,
        Span<float> y, ReadOnlySpan<int> sy, TensorBinaryOperation op, CancellationToken ct = default)
        => BinaryCore(a, sa, b, sb, y, sy, op, false, ct);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void BinaryCore(ReadOnlySpan<float> a, ReadOnlySpan<int> sa, ReadOnlySpan<float> b, ReadOnlySpan<int> sb,
        Span<float> y, ReadOnlySpan<int> sy, TensorBinaryOperation op, bool vectorize, CancellationToken ct)
    {
        Validate(a, sa, y, sy); if (b.Length != Count(sb)) throw new ArgumentException("Tensor length mismatch."); TensorOps.RequireDistinct(b, y); Distinct(sb,y);
        RequireBroadcast(sa, sy); RequireBroadcast(sb, sy); RequireBroadcastResult(sa,sb,sy);
        // Avoid rebuilding enum metadata on the inference thread after a collection.
        if ((uint)op > (uint)TensorBinaryOperation.Pow) throw new ArgumentException("Unknown arithmetic.");
        ct.ThrowIfCancellationRequested();
        if (y.IsEmpty) return;
        // Merge adjacent axes with identical strides. Broadcast indexing is paid once per plane.
        int run = 1;
        bool scalarA = false, scalarB = false;
        for (int d = 1; d <= sy.Length; d++)
        {
            if (sy[^d] == 1) continue;
            bool nextA = d > sa.Length || sa[^d] == 1;
            bool nextB = d > sb.Length || sb[^d] == 1;
            if (run > 1 && (nextA != scalarA || nextB != scalarB)) break;
            scalarA = nextA;
            scalarB = nextB;
            run *= sy[^d];
        }
        for (int offset = 0; offset < y.Length; offset += run)
        {
            int ai = a.Length == y.Length ? offset : BroadcastIndex(offset, sa, sy);
            int bi = b.Length == y.Length ? offset : BroadcastIndex(offset, sb, sy);
            CpuArithmetic.Plane(a[ai..], b[bi..], y.Slice(offset, run), op, scalarA, scalarB, vectorize, ct);
        }
        ct.ThrowIfCancellationRequested();
    }
    public static void Unary(ReadOnlySpan<float> x, Span<float> y, TensorUnaryOperation op, float alpha = 0, float beta = 0, CancellationToken ct = default)
        => UnaryCore(x, y, op, alpha, beta, false, ct);

    internal static void UnaryCore(ReadOnlySpan<float> x, Span<float> y, TensorUnaryOperation op,
        float alpha, float beta, bool vectorize, CancellationToken ct)
    {
        if (x.Length != y.Length || !Enum.IsDefined(op)) throw new ArgumentException("Unary shape/operator mismatch."); TensorOps.RequireDistinct(x, y);
        if (!float.IsFinite(alpha) || !float.IsFinite(beta) || (op == TensorUnaryOperation.Clip && alpha > beta)) throw new ArgumentException("Invalid unary bounds.");
        ct.ThrowIfCancellationRequested();
        int i = 0;
        if (vectorize && op == TensorUnaryOperation.Clip && Avx2.IsSupported)
        {
            var lower = Vector256.Create(alpha);
            var upper = Vector256.Create(beta);
            for (; i <= y.Length - 8; i += 8)
            {
                if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
                // AVX selects the second operand for NaN or equal values. Keep
                // the input there to preserve NaNs and signed zero like Math.Clamp.
                var value = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(x), (nuint)i);
                Avx.Min(upper, Avx.Max(lower, value)).CopyTo(y[i..]);
            }
        }
        for (; i < y.Length; i++) { if ((i & 255) == 0) ct.ThrowIfCancellationRequested(); float v = x[i]; y[i] = op switch { TensorUnaryOperation.Erf => Erf(v), TensorUnaryOperation.Relu => MathF.Max(0, v), TensorUnaryOperation.Sqrt => MathF.Sqrt(v), TensorUnaryOperation.HardSigmoid => Math.Clamp(alpha * v + beta, 0, 1), TensorUnaryOperation.Clip => Math.Clamp(v, alpha, beta), _ => v >= 0 ? 1 / (1 + MathF.Exp(-v)) : MathF.Exp(v) / (1 + MathF.Exp(v)) }; }
        ct.ThrowIfCancellationRequested();
    }
    // Abramowitz and Stegun 7.1.26, as in TransformerKernels.GeluErf.
    private static float Erf(float value)
    {
        if (value == 0) return value;
        double z = Math.Abs((double)value), t = 1 / (1 + .3275911 * z);
        double erfc = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.Exp(-z * z);
        return (float)Math.CopySign(1 - erfc, value);
    }
    public static void ReshapeShape(ReadOnlySpan<int> source, ReadOnlySpan<long> requested, Span<int> target)
    {
        int total = Count(source); if (requested.Length != target.Length || target.Length > 5) throw new ArgumentException("Reshape rank mismatch.");
        Span<int> computed = stackalloc int[target.Length]; long known = 1; int inferred = -1;
        for (int i = 0; i < requested.Length; i++) { long v = requested[i]; if (v == 0) { if (i >= source.Length) throw new ArgumentException("Reshape zero axis."); v = source[i]; } if (v == -1) { if (inferred >= 0) throw new ArgumentException("Multiple inferred dimensions."); inferred = i; computed[i] = 1; } else { if (v < 0 || v > int.MaxValue) throw new ArgumentException("Invalid reshape dimension."); computed[i] = (int)v; known = checked(known * v); } }
        if (inferred >= 0) { if (known == 0 || total % known != 0) throw new ArgumentException("Ambiguous reshape."); computed[inferred] = checked((int)(total / known)); }
        if (Count(computed) != total) throw new ArgumentException("Reshape count mismatch."); computed.CopyTo(target);
    }
    public static void Copy(ReadOnlySpan<float> x, ReadOnlySpan<int> sx, Span<float> y, ReadOnlySpan<int> sy, CancellationToken ct = default)
    { Validate(x, sx, y, sy); if (x.Length != y.Length) throw new ArgumentException("Reshape count mismatch."); ct.ThrowIfCancellationRequested(); x.CopyTo(y); ct.ThrowIfCancellationRequested(); }
    public static void Transpose(ReadOnlySpan<float> x, ReadOnlySpan<int> sx, Span<float> y, ReadOnlySpan<int> sy, ReadOnlySpan<int> perm, CancellationToken ct = default)
    {
        Validate(x, sx, y, sy); Distinct(perm,y); if (perm.Length != sx.Length || sy.Length != sx.Length) throw new ArgumentException("Permutation rank mismatch.");
        Span<int> strides = stackalloc int[5]; Strides(sx, strides); int mask = 0;
        for (int i = 0; i < perm.Length; i++) { int a = perm[i]; if ((uint)a >= (uint)sx.Length || (mask & (1 << a)) != 0 || sy[i] != sx[a]) throw new ArgumentException("Invalid permutation."); mask |= 1 << a; }
        ct.ThrowIfCancellationRequested();
        // Move contiguous spatial planes to channel-last order without per-element division.
        if (perm is [0, 2, 1] or [0, 2, 3, 1])
        {
            if (x.IsEmpty) return;
            int channels = sx[1], spatial = strides[1], batch = strides[0];
            for (int offset = 0; offset < x.Length; offset += batch)
            for (int c = 0; c < channels;)
            {
                int end = c + Math.Min(channels - c, 32);
                for (int t = 0; t < spatial; t++)
                {
                    if ((t & 31) == 0) ct.ThrowIfCancellationRequested();
                    for (int k = c; k < end; k++)
                        y[offset + t * channels + k] = x[offset + k * spatial + t];
                }
                c = end;
            }
            ct.ThrowIfCancellationRequested();
            return;
        }
        if (y.IsEmpty) return;
        // Copy a whole trailing run per index. Walk a strided last axis directly
        // when the permutation leaves no contiguous suffix.
        int outer = sy.Length, run = 1;
        while (outer > 0 && perm[outer - 1] == outer - 1) run *= sy[--outer];
        int step = 1;
        if (run == 1 && outer > 0)
        {
            run = sy[--outer];
            step = strides[perm[outer]];
        }
        for (int i = 0; i < y.Length; i += run)
        {
            ct.ThrowIfCancellationRequested();
            int index = i / run, input = 0;
            for (int a = outer - 1; a >= 0; a--)
            {
                input += index % sy[a] * strides[perm[a]];
                index /= sy[a];
            }
            if (step == 1) CopyRun(x.Slice(input, run), y[i..], ct);
            else for (int j = 0; j < run; j++)
            {
                if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                y[i + j] = x[input + j * step];
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    private static void CopyRun(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct)
    {
        while (x.Length > 4096)
        {
            ct.ThrowIfCancellationRequested();
            x[..4096].CopyTo(y);
            x = x[4096..];
            y = y[4096..];
        }
        x.CopyTo(y);
    }
    public static void SqueezeShape(ReadOnlySpan<int> source, ReadOnlySpan<int> axes, Span<int> target)
    {
        Count(source); if(target.Length>5) throw new ArgumentException("Squeeze output rank."); int mask = 0;
        foreach (int a in axes) { int axis = Axis(a, source.Length); if (source[axis] != 1 || (mask & (1 << axis)) != 0) throw new ArgumentException("Invalid squeeze."); mask |= 1 << axis; }
        Span<int> computed = stackalloc int[5]; int j = 0; for (int i = 0; i < source.Length; i++) if ((mask & (1 << i)) == 0) computed[j++] = source[i];
        if (j != target.Length) throw new ArgumentException("Squeeze rank mismatch."); computed[..j].CopyTo(target);
    }
    // ONNX Slice indices remain Int64 through normalization, including MIN/MAX sentinels.
    public static void SliceParameters(ReadOnlySpan<int> source, ReadOnlySpan<long> starts, ReadOnlySpan<long> ends, ReadOnlySpan<long> axes, ReadOnlySpan<long> steps, Span<int> offsets, Span<long> increments, Span<int> target)
    {
        Count(source); if (offsets.Length != source.Length || increments.Length != source.Length || target.Length != source.Length || starts.Length != ends.Length || axes.Length != starts.Length || steps.Length != starts.Length) throw new ArgumentException("Slice rank mismatch.");
        Span<int> sizes=stackalloc int[5], origins=stackalloc int[5]; Span<long> advances=stackalloc long[5];
        source.CopyTo(sizes); origins.Clear(); advances.Fill(1); int mask = 0;
        for (int i = 0; i < starts.Length; i++)
        {
            int a = Axis(checked((int)axes[i]), source.Length); long d = source[a], step = steps[i]; if (step == 0 || (mask & (1 << a)) != 0) throw new ArgumentException("Invalid slice step/axis."); mask |= 1 << a;
            long start = starts[i], end = ends[i];
            if (start < 0) start = start < -d ? (step > 0 ? 0 : -1) : start + d;
            if (end < 0) end = end < -d ? (step > 0 ? 0 : -1) : end + d;
            start = Math.Clamp(start, step > 0 ? 0 : -1, step > 0 ? d : d - 1); end = Math.Clamp(end, step > 0 ? 0 : -1, step > 0 ? d : d - 1);
            long distance = step > 0 ? end - start : start - end; ulong magnitude = step < 0 ? (ulong)(-(step + 1)) + 1 : (ulong)step;
            sizes[a] = distance <= 0 ? 0 : checked((int)(1 + ((ulong)distance - 1) / magnitude)); origins[a] = (int)start; advances[a] = step;
        }
        Count(sizes[..source.Length]); sizes[..source.Length].CopyTo(target); origins[..source.Length].CopyTo(offsets); advances[..source.Length].CopyTo(increments);
    }
    public static void Slice(ReadOnlySpan<float> x, ReadOnlySpan<int> sx, Span<float> y, ReadOnlySpan<int> sy, ReadOnlySpan<int> offsets, ReadOnlySpan<long> steps, CancellationToken ct = default)
    {
        Validate(x, sx, y, sy); Distinct(offsets,y); Distinct(steps,y); if (sx.Length != sy.Length || offsets.Length != sx.Length || steps.Length != sx.Length) throw new ArgumentException("Slice rank mismatch.");
        Span<int> strides = stackalloc int[5]; Strides(sx, strides);
        for (int a = 0; a < sx.Length; a++) { if (steps[a] == 0) throw new ArgumentException("Zero slice step."); if (sy[a] > 0) { long last = checked(offsets[a] + checked((sy[a] - 1L) * steps[a])); if (offsets[a] < 0 || offsets[a] >= sx[a] || last < 0 || last >= sx[a]) throw new ArgumentException("Slice out of bounds."); } }
        ct.ThrowIfCancellationRequested();
        if (y.IsEmpty) return;
        int outer = sy.Length, run = 1;
        while (outer > 0 && steps[outer - 1] == 1)
        {
            run *= sy[--outer];
            if (sy[outer] != sx[outer]) break;
        }
        int origin = 0;
        for (int a = outer; a < sy.Length; a++) origin += offsets[a] * strides[a];
        for (int i = 0; i < y.Length; i += run)
        {
            ct.ThrowIfCancellationRequested();
            int index = i / run;
            long src = origin;
            for (int a = outer - 1; a >= 0; a--)
            {
                src += (offsets[a] + index % sy[a] * steps[a]) * strides[a];
                index /= sy[a];
            }
            CopyRun(x.Slice((int)src, run), y[i..], ct);
        }
        ct.ThrowIfCancellationRequested();
    }
    public static void ReduceMean(ReadOnlySpan<float> x, ReadOnlySpan<int> sx, Span<float> y, ReadOnlySpan<int> sy, ReadOnlySpan<int> axes, bool keepDims, CancellationToken ct = default)
    {
        Validate(x, sx, y, sy); Distinct(axes,y); int mask = 0, reduced = 1, outAxis = 0;
        foreach (int a in axes) { int axis = Axis(a, sx.Length); if ((mask & (1 << axis)) != 0) throw new ArgumentException("Duplicate reduction axis."); mask |= 1 << axis; reduced = checked(reduced * sx[axis]); }
        if (axes.IsEmpty) { mask=(1<<sx.Length)-1; reduced=Count(sx); }
        for (int i = 0; i < sx.Length; i++) { if ((mask & (1 << i)) == 0 || keepDims) { if (outAxis >= sy.Length || sy[outAxis++] != ((mask & (1 << i)) == 0 ? sx[i] : 1)) throw new ArgumentException("Reduction output mismatch."); } }
        if (outAxis != sy.Length || reduced == 0 && y.Length != 0) throw new ArgumentException("Undefined empty reduction.");
        Span<int> strides = stackalloc int[5]; Strides(sx, strides); ct.ThrowIfCancellationRequested();
        if (sx.Length > 0 && mask == (1 << (sx.Length - 1)))
        {
            for (int i = 0; i < y.Length; i++)
            {
                double sum = 0;
                var row = x.Slice(i * reduced, reduced);
                for (int j = 0; j < row.Length; j++)
                {
                    if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                    sum += row[j];
                }
                y[i] = (float)(sum / reduced);
            }
            ct.ThrowIfCancellationRequested();
            return;
        }
        // Independent per-output double accumulator avoids an unaccounted double-sized tensor.
        for (int o = 0; o < y.Length; o++) { ct.ThrowIfCancellationRequested(); int index = o, src = 0, j = sy.Length - 1; for (int a = sx.Length - 1; a >= 0; a--) { if ((mask & (1 << a)) == 0) { src += index % sy[j] * strides[a]; index /= sy[j--]; } else if (keepDims) j--; } double sum = 0; for (int r = 0; r < reduced; r++) { if ((r & 255) == 0) ct.ThrowIfCancellationRequested(); int ri = r, p = src; for (int a = sx.Length - 1; a >= 0; a--) if ((mask & (1 << a)) != 0) { p += ri % sx[a] * strides[a]; ri /= sx[a]; } sum += x[p]; } y[o] = (float)(sum / reduced); }
        ct.ThrowIfCancellationRequested();
    }
    // Concat writes one input into its assigned axis range; the executor validates all inputs first.
    public static void ConcatPart(ReadOnlySpan<float> x, ReadOnlySpan<int> sx, Span<float> y, ReadOnlySpan<int> sy, int axis, int offset, CancellationToken ct = default)
    {
        Validate(x, sx, y, sy); axis = Axis(axis, sx.Length); if (sx.Length != sy.Length || offset < 0 || sx[axis] > sy[axis] - offset) throw new ArgumentException("Concat range mismatch.");
        int inner = 1, outer = 1; for (int i = 0; i < sx.Length; i++) { if (i != axis && sx[i] != sy[i]) throw new ArgumentException("Concat shape mismatch."); if (i < axis) outer = checked(outer * sx[i]); if (i > axis) inner = checked(inner * sx[i]); }
        ct.ThrowIfCancellationRequested(); for (int i = 0; i < outer; i++) { ct.ThrowIfCancellationRequested(); x.Slice(i * sx[axis] * inner, sx[axis] * inner).CopyTo(y.Slice((i * sy[axis] + offset) * inner)); } ct.ThrowIfCancellationRequested();
    }
    public static void Gemm(ReadOnlySpan<float> a, ReadOnlySpan<int> sa, ReadOnlySpan<float> b, ReadOnlySpan<int> sb, ReadOnlySpan<float> bias, ReadOnlySpan<int> sc, Span<float> y, ReadOnlySpan<int> sy, bool transA, bool transB, float alpha, float beta, CancellationToken ct = default)
    {
        Validate(a, sa, y, sy); Distinct(sb,y); Distinct(sc,y); if (sa.Length != 2 || sb.Length != 2 || sy.Length != 2 || b.Length != Count(sb) || bias.Length != Count(sc)) throw new ArgumentException("Gemm rank mismatch."); TensorOps.RequireDistinct(b, y); TensorOps.RequireDistinct(bias, y); RequireBroadcast(sc, sy);
        int m = sa[transA ? 1 : 0], k = sa[transA ? 0 : 1], n = sb[transB ? 0 : 1];
        if (sb[transB ? 1 : 0] != k || sy[0] != m || sy[1] != n || !float.IsFinite(alpha) || !float.IsFinite(beta)) throw new ArgumentException("Gemm dimensions/coefficients mismatch.");
        ct.ThrowIfCancellationRequested(); for (int i = 0; i < m; i++) for (int j = 0; j < n; j++) { if ((j & 31) == 0) ct.ThrowIfCancellationRequested(); double sum = 0; for (int t = 0; t < k; t++) { if ((t & 255) == 0) ct.ThrowIfCancellationRequested(); sum += (double)a[transA ? t * m + i : i * k + t] * b[transB ? j * k + t : t * n + j]; } y[i * n + j] = (float)(alpha * sum + beta * bias[BroadcastIndex(i * n + j, sc, sy)]); } ct.ThrowIfCancellationRequested();
    }
    public static void MatMul(ReadOnlySpan<float> a, ReadOnlySpan<int> sa, ReadOnlySpan<float> b, ReadOnlySpan<int> sb, Span<float> y, ReadOnlySpan<int> sy, CancellationToken ct = default)
        => MatMulCore(a, sa, b, sb, y, sy, null, ct);

    internal static void MatMulCore(ReadOnlySpan<float> a, ReadOnlySpan<int> sa, ReadOnlySpan<float> b,
        ReadOnlySpan<int> sb, Span<float> y, ReadOnlySpan<int> sy, CpuKernelDispatch? cpu, CancellationToken ct)
    {
        Validate(a, sa, y, sy); Distinct(sb,y); if (sa.Length < 2 || sb.Length < 2 || sy.Length < 2 || b.Length != Count(sb)) throw new ArgumentException("MatMul rank mismatch."); TensorOps.RequireDistinct(b, y);
        int m = sa[^2], k = sa[^1], n = sb[^1]; if (sb[^2] != k || sy[^2] != m || sy[^1] != n) throw new ArgumentException("MatMul dimensions mismatch."); RequireBroadcast(sa[..^2], sy[..^2]); RequireBroadcast(sb[..^2], sy[..^2]); RequireBroadcastResult(sa[..^2],sb[..^2],sy[..^2]); int batches = Count(sy[..^2]);
        ct.ThrowIfCancellationRequested();
        if (y.IsEmpty) return;
        for (int batch = 0; batch < batches; batch++)
        {
            int ai = BroadcastIndex(batch, sa[..^2], sy[..^2]) * m * k;
            int bi = BroadcastIndex(batch, sb[..^2], sy[..^2]) * k * n;
            int firstRow = 0;
            if (cpu?.Mode == CpuKernelMode.Avx2 && n >= 8 && m >= 4 && k > 0)
            {
                firstRow = m / 4 * 4;
                PackedLinear.MultiplyRows(cpu, a.Slice(ai, firstRow * k), b.Slice(bi, k * n),
                    y.Slice(batch * m * n, firstRow * n), firstRow, k, n, ct);
            }
            for (int i = firstRow; i < m; i++)
            for (int j = 0; j < n; j++)
            {
                if ((j & 31) == 0) ct.ThrowIfCancellationRequested();
                double sum = 0;
                for (int t = 0; t < k; t++)
                {
                    if ((t & 255) == 0) ct.ThrowIfCancellationRequested();
                    sum += (double)a[ai + i * k + t] * b[bi + t * n + j];
                }
                y[(batch * m + i) * n + j] = (float)sum;
            }
        }
        ct.ThrowIfCancellationRequested();
    }
    // ONNX opset 12 flattens dimensions from axis onward for Softmax.
    public static void Softmax(ReadOnlySpan<float> x, ReadOnlySpan<int> shape, Span<float> y, int axis, CancellationToken ct = default)
        => Softmax(x, shape, y, axis, true, ct);

    public static void Softmax(ReadOnlySpan<float> x, ReadOnlySpan<int> shape, Span<float> y, int axis,
        bool flattenTrailing, CancellationToken ct = default)
    {
        ValidateInPlace(x, shape, y, shape);
        axis = Axis(axis, shape.Length);
        if (flattenTrailing || axis == shape.Length - 1)
        {
            int rows = 1, columns = 1;
            for (int i = 0; i < shape.Length; i++)
            {
                if (i < axis) rows = checked(rows * shape[i]);
                else columns = checked(columns * shape[i]);
            }
            TransformerKernels.SoftmaxRowsInPlace(x, y, rows, columns, ct);
            return;
        }

        int outer = Count(shape[..axis]), inner = shape[axis], tail = Count(shape[(axis + 1)..]);
        TensorOps.RequireFinite(x, ct);
        for (int batch = 0; batch < outer; batch++)
        {
            int baseIndex = batch * inner * tail;
            for (int column = 0; column < tail; column++)
            {
                if ((column & 1023) == 0) ct.ThrowIfCancellationRequested();
                double max = x[baseIndex + column];
                for (int lane = 1; lane < inner; lane++)
                {
                    if ((lane & 255) == 0) ct.ThrowIfCancellationRequested();
                    max = Math.Max(max, x[baseIndex + lane * tail + column]);
                }
                double sum = 0;
                for (int lane = 0; lane < inner; lane++)
                {
                    if ((lane & 255) == 0) ct.ThrowIfCancellationRequested();
                    sum += Math.Exp(x[baseIndex + lane * tail + column] - max);
                }
                for (int lane = 0; lane < inner; lane++)
                {
                    if ((lane & 255) == 0) ct.ThrowIfCancellationRequested();
                    y[baseIndex + lane * tail + column] =
                        (float)(Math.Exp(x[baseIndex + lane * tail + column] - max) / sum);
                }
            }
        }
        ct.ThrowIfCancellationRequested();
    }
}
