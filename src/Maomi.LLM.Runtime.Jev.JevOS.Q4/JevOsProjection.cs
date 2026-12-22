using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

internal static class JevOsProjection
{
    [SkipLocalsInit]
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Run(CpuKernelDispatch cpu, uint type, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, Span<float> scratch, int rows, int stride, int count, bool foldGate, CancellationToken ct)
    {
        int width = input.Length / rows;
        int rowBytes = JevOsQuant.RowBytes(type, width);
        var panel = scratch[..(4 * width)];
        if (!foldGate)
        {
            if (type == 14)
                Columns<JevOsQuant.Q6K>(cpu, weights, input, output, panel, rows, stride, count, rowBytes, ct);
            else
                Columns<JevOsQuant.Q4K>(cpu, weights, input, output, panel, rows, stride, count, rowBytes, ct);
            return;
        }

        // One scheduler dispatch covers all 4608 columns. Each worker folds a
        // cache line of up values per token into its own disjoint gate slice.
        const int chunk = 16;
        if (type != 12 || rows is < 1 or > JevOsRuntime.MaximumPromptTokens || stride != JevOsProfile.FeedForward ||
            count % chunk != 0 || output.Length < (rows - 1) * stride + count)
            throw new ArgumentException("Invalid JevOS gate slice.");
        Span<float> up = stackalloc float[rows * chunk];
        for (int col = 0; col < count; col += chunk)
        {
            Columns<JevOsQuant.Q4K>(cpu, weights.Slice(col * rowBytes, chunk * rowBytes), input, up, panel,
                rows, chunk, chunk, rowBytes, ct);
            FoldGate(cpu, output[col..], up, rows, stride, ct);
        }
    }

    internal static void FoldGate(CpuKernelDispatch cpu, Span<float> output, ReadOnlySpan<float> up,
        int rows, int stride, CancellationToken ct)
    {
        const int chunk = 16;
        for (int row = 0; row < rows; row++)
        {
            if ((row & 15) == 0) ct.ThrowIfCancellationRequested();
            var gate = output.Slice(row * stride, chunk);
            var values = up.Slice(row * chunk, chunk);
            if (cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported)
            {
                for (int i = 0; i < chunk; i += 8)
                {
                    var scale = Vector256.Create(values[i..]);
                    if (Vector256.IsFinite(scale).AsInt32() != Vector256<int>.AllBitsSet)
                        throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite model computation.", "weights");
                    var x = Vector256.Create(gate[i..]);
                    (Vector256.Create(Silu(x.GetLower(), cpu.UsesFma), Silu(x.GetUpper(), cpu.UsesFma)) * scale).CopyTo(gate[i..]);
                }
                continue;
            }
            for (int i = 0; i < chunk; i++)
            {
                if (!float.IsFinite(values[i]))
                    throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite model computation.", "weights");
                double x = gate[i], exp = Math.Exp(-Math.Abs(x));
                gate[i] = (float)(x >= 0 ? x / (1 + exp) : x * exp / (1 + exp)) * values[i];
            }
        }
    }

    private static Vector128<float> Silu(Vector128<float> values, bool fma)
    {
        var x = Avx.ConvertToVector256Double(values);
        var negative = -Vector256.Abs(x);
        var exp = fma ? ExpNegative(negative) : Vector256.Create(Math.Exp(negative[0]), Math.Exp(negative[1]),
            Math.Exp(negative[2]), Math.Exp(negative[3]));
        var numerator = Avx.BlendVariable(x, x * exp, x);
        return Avx.ConvertToVector128Single(numerator / (Vector256<double>.One + exp));
    }

    // Reduce x = k * ln(2) + r to |r| <= ln(2)/2. The degree-13
    // Taylor remainder on this interval is below 6e-18.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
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

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Columns<T>(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, Span<float> panel, int rows, int stride, int count, int rowBytes, CancellationToken ct) where T : struct
    {
        if (rows == 1 && typeof(T) == typeof(JevOsQuant.Q4K) && JevOsQuant.TrySingle(cpu, weights, input, output, count, ct)) return;
        int width = input.Length / rows;
        bool direct = rows >= 12 && width is 1536 or 2048 or 4608 &&
            cpu.UsesFma && cpu.Mode == CpuKernelMode.Avx2 && Fma.IsSupported && Avx2.IsSupported;
        if (direct)
        {
            // Revisit the compressed column range while a block of activations fits in L2.
            // Each 3x4 accumulator stays in registers over the full reduction width.
            int block = width == 4608 ? 72 : 180;
            for (int start = 0; start < rows; start += block)
            {
                int length = Math.Min(block, rows - start);
                int triples = length - length % 3;
                var source = input.Slice(start * width, length * width);
                for (int col = 0; col < count; col += 4)
                {
                    JevOsQuant.Decode<T>(cpu, weights.Slice(col * rowBytes, 4 * rowBytes), panel, ct);
                    var target = output[(start * stride + col)..];
                    if (triples > 0)
                        ProjectRows<Three>(panel, source, target, triples, width, stride, ct);
                    if (length - triples == 2)
                        ProjectRows<Two>(panel, source[(triples * width)..], target[(triples * stride)..], 2, width, stride, ct);
                    if (length - triples == 1)
                        ProjectRows<One>(panel, source[(triples * width)..], target[(triples * stride)..], 1, width, stride, ct);
                }
            }
            return;
        }
        for (int col = 0; col < count; col += 4)
        {
            JevOsQuant.Decode<T>(cpu, weights.Slice(col * rowBytes, 4 * rowBytes), panel, ct);
            var target = output[col..];
            if (JevPanel.TryProject(cpu, panel, input, target, rows, stride, ct)) continue;
            if (MappedLinear.TryFloat32(cpu, MemoryMarshal.AsBytes(panel), input, target, rows, stride, ct)) continue;
            cpu.Gemm(new ReadOnlyMatrixView(panel, 4, width, width), new ReadOnlyMatrixView(input, rows, width, width),
                new MatrixView(target, rows, 4, stride), ct);
        }
    }

    private readonly struct One;
    private readonly struct Two;
    private readonly struct Three;

    // Compile the three-row loop and both tails at full optimization from
    // first use. The JIT eliminates the missing rows in each specialization.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ProjectRows<T>(ReadOnlySpan<float> panel, ReadOnlySpan<float> input,
        Span<float> output, int rows, int width, int stride, CancellationToken ct) where T : struct
    {
        bool validRows = typeof(T) == typeof(Three) ? rows % 3 == 0 :
            typeof(T) == typeof(Two) ? rows == 2 : rows == 1;
        if (!validRows || panel.Length != 4 * width || input.Length < rows * width ||
            output.Length < (rows - 1) * stride + 4)
            throw new ArgumentException("Invalid JevOS panel.");
        ref float w = ref MemoryMarshal.GetReference(panel);
        ref float w1 = ref Unsafe.Add(ref w, width);
        ref float w2 = ref Unsafe.Add(ref w1, width);
        ref float w3 = ref Unsafe.Add(ref w2, width);
        for (int row = 0; row < rows; row += 3)
        {
            ct.ThrowIfCancellationRequested();
            ref float x = ref MemoryMarshal.GetReference(input[(row * width)..]);
            ref float y = ref Unsafe.Add(ref x, typeof(T) == typeof(One) ? 0 : width);
            ref float z = ref Unsafe.Add(ref y, typeof(T) == typeof(Three) ? width : 0);
            ref float dest = ref output[row * stride];
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
            Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
            for (nuint k = 0; k < (nuint)width; k += 8)
            {
                var a = Vector256.LoadUnsafe(ref x, k);
                var b = typeof(T) == typeof(One) ? default : Vector256.LoadUnsafe(ref y, k);
                var c = typeof(T) == typeof(Three) ? Vector256.LoadUnsafe(ref z, k) : default;
                var v = Vector256.LoadUnsafe(ref w, k);
                a0 = Fma.MultiplyAdd(v, a, a0);
                if (typeof(T) != typeof(One)) b0 = Fma.MultiplyAdd(v, b, b0);
                if (typeof(T) == typeof(Three)) c0 = Fma.MultiplyAdd(v, c, c0);
                v = Vector256.LoadUnsafe(ref w1, k);
                a1 = Fma.MultiplyAdd(v, a, a1);
                if (typeof(T) != typeof(One)) b1 = Fma.MultiplyAdd(v, b, b1);
                if (typeof(T) == typeof(Three)) c1 = Fma.MultiplyAdd(v, c, c1);
                v = Vector256.LoadUnsafe(ref w2, k);
                a2 = Fma.MultiplyAdd(v, a, a2);
                if (typeof(T) != typeof(One)) b2 = Fma.MultiplyAdd(v, b, b2);
                if (typeof(T) == typeof(Three)) c2 = Fma.MultiplyAdd(v, c, c2);
                v = Vector256.LoadUnsafe(ref w3, k);
                a3 = Fma.MultiplyAdd(v, a, a3);
                if (typeof(T) != typeof(One)) b3 = Fma.MultiplyAdd(v, b, b3);
                if (typeof(T) == typeof(Three)) c3 = Fma.MultiplyAdd(v, c, c3);
            }
            Sum(a0, a1, a2, a3).StoreUnsafe(ref dest);
            if (typeof(T) != typeof(One)) Sum(b0, b1, b2, b3).StoreUnsafe(ref dest, (nuint)stride);
            if (typeof(T) == typeof(Three)) Sum(c0, c1, c2, c3).StoreUnsafe(ref dest, 2 * (nuint)stride);
        }
    }

    // Retain the same eight-lane reduction order as the generic panel.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Sum(Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        var ab0 = Avx.UnpackLow(a, b);
        var ab1 = Avx.UnpackHigh(a, b);
        var cd0 = Avx.UnpackLow(c, d);
        var cd1 = Avx.UnpackHigh(c, d);
        var x0 = Avx.Shuffle(ab0, cd0, 0x44);
        var x1 = Avx.Shuffle(ab0, cd0, 0xee);
        var x2 = Avx.Shuffle(ab1, cd1, 0x44);
        var x3 = Avx.Shuffle(ab1, cd1, 0xee);
        return Vector128<float>.Zero + x0.GetLower() + x1.GetLower() + x2.GetLower() + x3.GetLower()
            + x0.GetUpper() + x1.GetUpper() + x2.GetUpper() + x3.GetUpper();
    }
}
