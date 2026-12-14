using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Kernels;

/// <summary>
/// Dense [rows, width] by mapped [columns, width] projections. No weight packing or
/// input copies. On an unsupported shape or CPU, return false without writing output.
/// The FP32 lane order and requested FMA policy match CpuKernelDispatch.Gemm.
/// </summary>
public static class MappedLinear
{
    private readonly struct Float32;
    private readonly struct Float16;
    private readonly struct Q8;
    private readonly struct BFloat16;
    private readonly struct Fused;
    private readonly struct Separate;
    private readonly struct SingleRow;
    private readonly struct ThreeRows;

    /// <summary>Contiguous little-endian BF16. With segmented reduction, accumulate
    /// each 256-wide FP32 partial in FP64 and round once on output.</summary>
    public static bool TryBFloat16(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, bool segmented, CancellationToken ct = default)
        => TryProject<BFloat16>(cpu, weights, input, output, rows, segmented, ct);

    /// <summary>Contiguous little-endian FP32 weights.</summary>
    public static bool TryFloat32(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, CancellationToken ct = default)
        => TryProject<Float32>(cpu, weights, input, output, rows, false, ct);

    /// <summary>Write a tile of contiguous FP32 weight rows into a strided destination.</summary>
    public static bool TryFloat32(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int outputStride, CancellationToken ct = default)
        => TryProject<Float32>(cpu, weights, input, output, rows, false, ct, outputStride);

    /// <summary>Contiguous GGUF rows. Unsupported encodings return false.</summary>
    public static bool TryEncoded(CpuKernelDispatch cpu, WeightEncoding encoding, ReadOnlySpan<byte> weights,
        ReadOnlySpan<float> input, Span<float> output, int rows, CancellationToken ct = default)
        => encoding switch
        {
            WeightEncoding.F32 => TryFloat32(cpu, weights, input, output, rows, ct),
            WeightEncoding.F16 => TryProject<Float16>(cpu, weights, input, output, rows, false, ct),
            WeightEncoding.Q8_0 => TryProject<Q8>(cpu, weights, input, output, rows, false, ct),
            _ => false
        };

    private static bool TryProject<T>(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, bool segmented, CancellationToken ct, int? outputStride = null) where T : struct
    {
        ArgumentNullException.ThrowIfNull(cpu);
        if (rows <= 0 || input.Length % rows != 0 || (!outputStride.HasValue && output.Length % rows != 0))
            throw new ArgumentException("Projection row dimensions.");
        int width = input.Length / rows;
        if (typeof(T) == typeof(Q8) && width % 32 != 0)
            throw new ArgumentException("Q8_0 requires complete 32-element blocks.");
        int stride = typeof(T) == typeof(Q8) ? checked(width / 32 * 34) :
            checked(width * (typeof(T) == typeof(Float32) ? 4 : 2));
        if (stride == 0) return false;
        int columns = outputStride.HasValue ? weights.Length / stride : output.Length / rows;
        int destinationStride = outputStride ?? columns;
        if (destinationStride < columns || (long)(rows - 1) * destinationStride + columns > output.Length)
            throw new ArgumentException("Projection output stride or extent.");
        if (weights.Length != checked(columns * stride) || input.Overlaps(output) ||
            weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Projection storage extent or overlap.");
        ct.ThrowIfCancellationRequested();
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported || width is 0 or > 8192 || width % 8 != 0 || columns < 4)
            return false;
        int step = segmented ? 256 : width;
        if (cpu.UsesFma)
            Project<T, Fused>(weights, input, output, width, columns, rows, stride, destinationStride, step, ct);
        else
            Project<T, Separate>(weights, input, output, width, columns, rows, stride, destinationStride, step, ct);
        ct.ThrowIfCancellationRequested();
        return true;
    }

    private static void Project<T, TMath>(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output,
        int width, int columns, int rows, int stride, int destinationStride, int step, CancellationToken ct)
        where T : struct where TMath : struct
    {
        // Four consecutive weight rows remain hot across a prompt. Overlap the last
        // tile for odd vocabulary sizes; all writes are independent and deterministic.
        for (int col = 0; col < columns;)
        {
            col = Math.Min(col, columns - 4);
            ref readonly byte w = ref weights[col * stride];
            int row = 0;
            for (; row <= rows - 3; row += 3)
                Tile<T, TMath, ThreeRows>(in w, in input[row * width], output[(row * destinationStride + col)..],
                    width, stride, destinationStride, step, ct);
            for (; row < rows; row++)
                Tile<T, TMath, SingleRow>(in w, in input[row * width], output[(row * destinationStride + col)..],
                    width, stride, destinationStride, step, ct);
            col += 4;
        }
    }

    private static void Tile<T, TMath, TBatch>(ref readonly byte weights, ref readonly float input,
        Span<float> output, int width, int stride, int columns, int step, CancellationToken ct)
        where T : struct where TMath : struct where TBatch : struct
    {
        ref byte w0 = ref Unsafe.AsRef(in weights);
        ref byte w1 = ref Unsafe.Add(ref w0, stride);
        ref byte w2 = ref Unsafe.Add(ref w1, stride);
        ref byte w3 = ref Unsafe.Add(ref w2, stride);
        ref float x = ref Unsafe.AsRef(in input);
        bool multi = typeof(TBatch) == typeof(ThreeRows);
        Span<double> totals = stackalloc double[12];
        totals.Clear();
        for (int start = 0; start < width; start += step)
        {
            ct.ThrowIfCancellationRequested();
            int end = Math.Min(start + step, width);
            Vector256<float> a0 = default, a1 = default, a2 = default, a3 = default;
            Vector256<float> b0 = default, b1 = default, b2 = default, b3 = default;
            Vector256<float> c0 = default, c1 = default, c2 = default, c3 = default;
            // Every read is one complete vector: width and the segmented step
            // are multiples of eight, and only ThreeRows touches the next two rows.
            for (int k = start; k < end; k += 8)
            {
                var a = Vector256.LoadUnsafe(ref x, (nuint)k);
                var b = multi ? Vector256.LoadUnsafe(ref x, (nuint)(k + width)) : default;
                var c = multi ? Vector256.LoadUnsafe(ref x, (nuint)(k + width * 2)) : default;
                var v0 = Load<T>(ref w0, k);
                a0 = Add<TMath>(a0, v0, a);
                if (multi)
                {
                    b0 = Add<TMath>(b0, v0, b);
                    c0 = Add<TMath>(c0, v0, c);
                }
                var v1 = Load<T>(ref w1, k);
                a1 = Add<TMath>(a1, v1, a);
                if (multi)
                {
                    b1 = Add<TMath>(b1, v1, b);
                    c1 = Add<TMath>(c1, v1, c);
                }
                var v2 = Load<T>(ref w2, k);
                a2 = Add<TMath>(a2, v2, a);
                if (multi)
                {
                    b2 = Add<TMath>(b2, v2, b);
                    c2 = Add<TMath>(c2, v2, c);
                }
                var v3 = Load<T>(ref w3, k);
                a3 = Add<TMath>(a3, v3, a);
                if (multi)
                {
                    b3 = Add<TMath>(b3, v3, b);
                    c3 = Add<TMath>(c3, v3, c);
                }
            }
            Sum(totals, a0, a1, a2, a3);
            if (multi)
            {
                Sum(totals[4..], b0, b1, b2, b3);
                Sum(totals[8..], c0, c1, c2, c3);
            }
        }
        for (int r = 0; r < (multi ? 3 : 1); r++)
            for (int j = 0; j < 4; j++) output[r * columns + j] = (float)totals[r * 4 + j];
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Load<T>(ref byte w, int k) where T : struct
    {
        if (typeof(T) == typeof(Float32))
            return Vector256.LoadUnsafe(ref w, (nuint)(k * 4)).AsSingle();
        if (typeof(T) == typeof(Q8))
        {
            // Each complete 34-byte block contains one scale and 32 signed bytes.
            ref byte block = ref Unsafe.Add(ref w, k / 32 * 34);
            var scale = ExpandHalf(Vector128.Create(Unsafe.ReadUnaligned<ushort>(ref block)));
            var q = Vector64.LoadUnsafe(ref block, (nuint)(2 + (k & 31))).AsSByte().ToVector128Unsafe();
            return Avx.Multiply(scale, Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(q)));
        }
        var bits = Vector128.LoadUnsafe(ref w, (nuint)(k * 2)).AsUInt16();
        if (typeof(T) == typeof(Float16))
            return ExpandHalf(bits);
        return Avx2.ShiftLeftLogical(Avx2.ConvertToVector256Int32(bits), 16).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ExpandHalf(Vector128<ushort> bits)
    {
        var raw = Avx2.ConvertToVector256Int32(bits);
        var sign = Avx2.ShiftLeftLogical(Avx2.And(raw, Vector256.Create(0x8000)), 16);
        var absolute = Avx2.And(raw, Vector256.Create(0x7fff));
        var rebased = Avx2.Add(Avx2.ShiftLeftLogical(absolute, 13), Vector256.Create(0x38000000)).AsSingle();
        // Subnormals use the same exponent as the smallest normal (2^-14).
        // Remove its leading one to recover exactly mantissa * 2^-24.
        var tiny = Avx.Multiply(Avx.ConvertToVector256Single(Avx2.And(raw, Vector256.Create(0x03ff))),
            Vector256.Create(1f / 16777216));
        var value = Avx.BlendVariable(rebased, tiny,
            Avx2.CompareGreaterThan(Vector256.Create(0x400), absolute).AsSingle());
        var special = Avx2.CompareGreaterThan(absolute, Vector256.Create(0x7bff));
        if (Avx.MoveMask(special.AsSingle()) != 0)
        {
            // Preserve infinity, NaN payloads and the BCL quiet-NaN convention.
            var mantissa = Avx2.And(raw, Vector256.Create(0x03ff));
            var payload = Avx2.Or(Avx2.ShiftLeftLogical(mantissa, 13), Vector256.Create(0x7f800000));
            var quiet = Avx2.And(Avx2.CompareGreaterThan(mantissa, Vector256<int>.Zero), Vector256.Create(0x400000));
            value = Avx.BlendVariable(value, Avx2.Or(payload, quiet).AsSingle(), special.AsSingle());
        }
        return Avx2.Or(value.AsInt32(), sign).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Add<T>(Vector256<float> sum, Vector256<float> w, Vector256<float> x)
        where T : struct => typeof(T) == typeof(Fused) ? Fma.MultiplyAdd(w, x, sum) : Avx.Add(sum, Avx.Multiply(w, x));

    private static void Sum(Span<double> totals, Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        totals[0] += Horizontal(a);
        totals[1] += Horizontal(b);
        totals[2] += Horizontal(c);
        totals[3] += Horizontal(d);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Horizontal(Vector256<float> v)
        => 0f + v.GetElement(0) + v.GetElement(1) + v.GetElement(2) + v.GetElement(3)
            + v.GetElement(4) + v.GetElement(5) + v.GetElement(6) + v.GetElement(7);
}
