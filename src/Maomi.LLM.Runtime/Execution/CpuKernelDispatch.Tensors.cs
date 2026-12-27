using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Execution;

public sealed partial class CpuKernelDispatch
{
    /// <summary>Output size along a single spatial axis with asymmetric padding.</summary>
    public static int ConvolutionExtent(int input, int kernel, int stride, int before, int after, int dilation)
        => ConvolutionKernels.ConvSize(input, kernel, stride, before, after, dilation);

    /// <summary>Dense NCHW convolution with OIHW weights. Padding order is top, left, bottom, right.</summary>
    public void Conv2D(ReadOnlySpan<float> input, ReadOnlySpan<int> inputShape,
        ReadOnlySpan<float> weights, ReadOnlySpan<int> weightShape, ReadOnlySpan<float> bias,
        Span<float> output, ReadOnlySpan<int> outputShape, ReadOnlySpan<int> strides, ReadOnlySpan<int> pads,
        ReadOnlySpan<int> dilations, int groups, CancellationToken ct = default)
        => ConvolutionKernels.Conv(input, inputShape, weights, weightShape, bias, output, outputShape,
            strides, pads, dilations, groups, ct, Mode, UsesFma, UsesFp32Fma, AllowAvx512);

    /// <summary>Broadcast two dense tensors, including scalars and channel planes.</summary>
    public void Binary(ReadOnlySpan<float> a, ReadOnlySpan<int> sa, ReadOnlySpan<float> b, ReadOnlySpan<int> sb,
        Span<float> y, ReadOnlySpan<int> sy, TensorBinaryOperation op, CancellationToken ct = default)
        => TensorTransformKernels.BinaryCore(a, sa, b, sb, y, sy, op,
            op == TensorBinaryOperation.Pow ? UsesFp32Fma : Mode != CpuKernelMode.Scalar, ct);

    public void HardSwish(ReadOnlySpan<float> x, Span<float> y, float alpha, float beta, CancellationToken ct = default)
    {
        if (x.Length != y.Length || !float.IsFinite(alpha) || !float.IsFinite(beta))
            throw new ArgumentException("Invalid hard swish dimensions or coefficients.");
        TensorOps.RequireDistinct(x, y);
        ct.ThrowIfCancellationRequested();
        int i = 0;
        if (Mode != CpuKernelMode.Scalar && Vector.IsHardwareAccelerated)
        {
            var scale = new Vector<float>(alpha);
            var shift = new Vector<float>(beta);
            for (; i <= x.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
                var v = new Vector<float>(x[i..]);
                var gate = Vector.Clamp(v * scale + shift, Vector<float>.Zero, Vector<float>.One);
                (gate * v).CopyTo(y[i..]);
            }
        }
        for (; i < x.Length; i++)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            y[i] = Math.Clamp(x[i] * alpha + beta, 0, 1) * x[i];
        }
        ct.ThrowIfCancellationRequested();
    }

    /// <summary>Stable sigmoid using exp(-abs(x)) for both signs.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Sigmoid(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct = default)
    {
        if (x.Length != y.Length) throw new ArgumentException("Sigmoid shape mismatch.");
        TensorOps.RequireDistinct(x, y);
        ct.ThrowIfCancellationRequested();
        int i = 0;
        if (UsesFp32Fma)
        {
            for (; i <= x.Length - 8; i += 8)
            {
                if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
                var v = Vector256.Create(x.Slice(i, 8));
                var e = Vector256.Exp(-Vector256.Abs(v));
                var numerator = Vector256.ConditionalSelect(Vector256.LessThan(v, Vector256<float>.Zero), e, Vector256<float>.One);
                (numerator / (Vector256<float>.One + e)).CopyTo(y[i..]);
            }
        }
        TensorTransformKernels.Unary(x[i..], y[i..], TensorUnaryOperation.Sigmoid, ct: ct);
    }

    // Odd rational fit x P(x²)/Q(x²) on [-4,4]. Positive coefficients
    // keep Q >= 1. Two independent Horner chains avoid an exponential.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ErfVector(Vector256<float> v)
    {
        var z = Vector256.Abs(v);
        var t = z * z;
        var q = Fma.MultiplyAdd(Vector256.Create(2.68050758e-7f), t, Vector256.Create(7.36081706e-5f));
        var p = Fma.MultiplyAdd(Vector256.Create(6.93482437e-6f), t, Vector256.Create(.000414636396f));
        q = Fma.MultiplyAdd(q, t, Vector256.Create(.00142406079f));
        p = Fma.MultiplyAdd(p, t, Vector256.Create(.00421962427f));
        q = Fma.MultiplyAdd(q, t, Vector256.Create(.0162932342f));
        p = Fma.MultiplyAdd(p, t, Vector256.Create(.0557753435f));
        q = Fma.MultiplyAdd(q, t, Vector256.Create(.11739378f));
        p = Fma.MultiplyAdd(p, t, Vector256.Create(.192459173f));
        q = Fma.MultiplyAdd(q, t, Vector256.Create(.503896097f));
        p = Fma.MultiplyAdd(p, t, Vector256.Create(1.12837919f));
        q = Fma.MultiplyAdd(q, t, Vector256<float>.One);
        var magnitude = Avx.Min(Vector256<float>.One, z * p / q);
        return Vector256.CopySign(Vector256.ConditionalSelect(Vector256.GreaterThanOrEqual(z, Vector256.Create(4f)),
            Vector256<float>.One, magnitude), v);
    }

    /// <summary>Compute x * (erf(x / divisor) + offset) in the same order as the separate operations.</summary>
    public void ErfGate(ReadOnlySpan<float> x, Span<float> y, float divisor, float offset, CancellationToken ct = default)
    {
        if (x.Length != y.Length || divisor == 0 || !float.IsFinite(divisor) || !float.IsFinite(offset))
            throw new ArgumentException("Invalid gate dimensions or coefficients.");
        TensorOps.RequireDistinct(x, y);
        ct.ThrowIfCancellationRequested();
        int i = 0;
        if (UsesFp32Fma)
        {
            var div = Vector256.Create(divisor);
            var shift = Vector256.Create(offset);
            for (; i <= x.Length - 8; i += 8)
            {
                if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
                var input = Vector256.Create(x.Slice(i, 8));
                (input * (ErfVector(input / div) + shift)).CopyTo(y[i..]);
            }
        }
        if (i < x.Length)
        {
            Span<float> tmp = stackalloc float[128];
            while (i < x.Length)
            {
                int count = Math.Min(tmp.Length, x.Length - i);
                for (int j = 0; j < count; j++) tmp[j] = x[i + j] / divisor;
                Erf(tmp[..count], y.Slice(i, count), ct);
                for (int j = 0; j < count; j++) y[i + j] = x[i + j] * (y[i + j] + offset);
                i += count;
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    public void Erf(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct = default)
    {
        if (x.Length != y.Length) throw new ArgumentException("Erf shape mismatch.");
        TensorOps.RequireDistinct(x, y);
        ct.ThrowIfCancellationRequested();
        int i = 0;
        if (Mode == CpuKernelMode.Avx2 && Vector256.IsHardwareAccelerated)
        {
            if (UsesFp32Fma)
            {
                for (; i <= x.Length - 8; i += 8)
                {
                    if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
                    var v = Vector256.Create(x.Slice(i, 8));
                    ErfVector(v).CopyTo(y[i..]);
                }
            }
            for (; i <= x.Length - 4; i += 4)
            {
                if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
                var v = Vector128.Create(x.Slice(i, 4));
                var z = Vector256.Abs(Vector256.WidenLower(Vector256.Create(v, Vector128<float>.Zero)));
                var t = Vector256<double>.One / (Vector256<double>.One + .3275911 * z);
                var poly = ((((1.061405429 * t - Vector256.Create(1.453152027)) * t + Vector256.Create(1.421413741))
                    * t - Vector256.Create(.284496736)) * t + Vector256.Create(.254829592)) * t;
                var result = Vector256<double>.One - poly * Vector256.Exp(-z * z);
                var magnitude = Vector256.Narrow(result, result).GetLower();
                Vector128.ConditionalSelect(Vector128.Equals(v, Vector128<float>.Zero), v,
                    Vector128.CopySign(magnitude, v)).CopyTo(y[i..]);
            }
        }
        TensorTransformKernels.Unary(x[i..], y[i..], TensorUnaryOperation.Erf, ct: ct);
    }

    /// <summary>Broadcast leading dimensions, multiplying the final two axes of each batch.</summary>
    public void MatMul(ReadOnlySpan<float> a, ReadOnlySpan<int> sa, ReadOnlySpan<float> b, ReadOnlySpan<int> sb,
        Span<float> y, ReadOnlySpan<int> sy, CancellationToken ct = default)
        => TensorTransformKernels.MatMulCore(a, sa, b, sb, y, sy, this, ct);

    /// <summary>Normalize rows after flattening all dimensions from axis onward (opset 12).</summary>
    public void Softmax(ReadOnlySpan<float> x, ReadOnlySpan<int> shape, Span<float> y, int axis, CancellationToken ct = default)
        => Softmax(x, shape, y, axis, true, ct);

    public void Softmax(ReadOnlySpan<float> x, ReadOnlySpan<int> shape, Span<float> y, int axis,
        bool flattenTrailing, CancellationToken ct = default)
    {
        axis = TensorTransformKernels.Axis(axis, shape.Length);
        if (!UsesFp32Fma || !flattenTrailing && axis != shape.Length - 1)
        {
            TensorTransformKernels.Softmax(x, shape, y, axis, flattenTrailing, ct);
            return;
        }
        TensorTransformKernels.ValidateInPlace(x, shape, y, shape);
        int columns = flattenTrailing
            ? TensorTransformKernels.Count(shape[axis..])
            : shape[^1];
        RowSoftmax.Normalize(x, y, columns, ct);
    }

    /// <summary>Row-major [rows,inner] × [inner,columns] plus one bias per column.</summary>
    public void Linear(ReadOnlySpan<float> a, ReadOnlySpan<float> weights, ReadOnlySpan<float> bias,
        Span<float> y, int rows, int inner, int columns, CancellationToken ct = default)
    {
        if (a.Length != TensorOps.ElementCount(rows, inner) || weights.Length != TensorOps.ElementCount(inner, columns)
            || y.Length != TensorOps.ElementCount(rows, columns) || bias.Length != columns)
            throw new ArgumentException("Linear dimensions.");
        TensorOps.RequireDistinct(a, y);
        TensorOps.RequireDistinct(weights, y);
        TensorOps.RequireDistinct(bias, y);
        PackedLinear.Compute(this, a, weights, bias, y, rows, inner, columns, false, ct);
    }
}
