using System.Numerics;
using System.Runtime.CompilerServices;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Kernels;

internal static class CpuArithmetic
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Plane(ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> y,
        TensorBinaryOperation op, bool scalarA, bool scalarB, bool vectorize, CancellationToken ct)
    {
        int i = 0;
        ct.ThrowIfCancellationRequested();
        if (vectorize && op == TensorBinaryOperation.Pow && scalarB && b[0] == 2f)
        {
            b = a;
            scalarB = scalarA;
            op = TensorBinaryOperation.Mul;
        }
        if (vectorize && Vector.IsHardwareAccelerated && op != TensorBinaryOperation.Pow)
        {
            Vector<float> ax = new(a[0]), bx = new(b[0]);
            for (; i <= y.Length - Vector<float>.Count; i += Vector<float>.Count)
            {
                if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
                var x = scalarA ? ax : new Vector<float>(a[i..]);
                var z = scalarB ? bx : new Vector<float>(b[i..]);
                var result = op switch
                {
                    TensorBinaryOperation.Add => x + z,
                    TensorBinaryOperation.Sub => x - z,
                    TensorBinaryOperation.Mul => x * z,
                    _ => x / z
                };
                result.CopyTo(y[i..]);
            }
        }
        for (; i < y.Length; i++)
        {
            if ((i & 255) == 0) ct.ThrowIfCancellationRequested();
            float x = a[scalarA ? 0 : i], z = b[scalarB ? 0 : i];
            y[i] = op switch
            {
                TensorBinaryOperation.Add => x + z,
                TensorBinaryOperation.Sub => x - z,
                TensorBinaryOperation.Mul => x * z,
                TensorBinaryOperation.Div => x / z,
                _ => MathF.Pow(x, z)
            };
        }
    }
}
