using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

internal static class JevOsQuant
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Sum(Vector256<float> v) =>
        0f + v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];

    internal static bool TrySingle(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights,
        ReadOnlySpan<float> input, Span<float> output, int columns, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !cpu.UsesFma ||
            !Avx2.IsSupported || !Fma.IsSupported) return false;
        int stride = RowBytes(12, input.Length);
        if (columns < 1 || stride == 0 || weights.Length != (long)columns * stride || output.Length < columns ||
            input.Overlaps(output) || weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid Q4_K single-row storage.");
        // Independent column accumulators hide FMA latency without changing the
        // order in which each lane consumes its input. Odd column counts keep the original loop.
        if ((columns & 1) == 0)
        {
            for (int col = 0; col < columns; col += 2)
            {
                ct.ThrowIfCancellationRequested();
                DotPair(weights.Slice(col * stride, 2 * stride), input, output.Slice(col, 2), stride, ct);
            }
            ct.ThrowIfCancellationRequested();
            return true;
        }
        for (int col = 0; col < columns; col++)
        {
            ct.ThrowIfCancellationRequested();
            output[col] = Sum(Project4<Dot>(weights.Slice(col * stride, stride), default, input, ct));
        }
        ct.ThrowIfCancellationRequested();
        return true;
    }

    internal static int RowBytes(uint type, int width) => type switch
    {
        12 when width % 256 == 0 => checked(width / 256 * 144),
        14 when width % 256 == 0 => checked(width / 256 * 210),
        _ => throw new ArgumentException("Invalid JevOS quantized row.")
    };

    internal readonly struct Q4K;
    internal readonly struct Q6K;

    // Each closed value type gives the JIT a fixed block layout for the whole column range.
    internal static void Decode<T>(CpuKernelDispatch cpu, ReadOnlySpan<byte> src, Span<float> dst, CancellationToken ct)
        where T : struct
    {
        int blockSize = typeof(T) == typeof(Q4K) ? 144 : 210;
        if (dst.Length % 256 != 0 || src.Length != dst.Length / 256 * blockSize || src.Overlaps(MemoryMarshal.AsBytes(dst)))
            throw new ArgumentException("Invalid K-quant storage.");
        bool simd = cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported;
        if (typeof(T) == typeof(Q4K))
        {
            if (simd && cpu.UsesFma && Fma.IsSupported)
            {
                Decode4(src, dst, ct);
                ct.ThrowIfCancellationRequested();
                return;
            }
            if (simd) Project4<Panel>(src, dst, default, ct);
            else Project4<Scalar>(src, dst, default, ct);
            ct.ThrowIfCancellationRequested();
            return;
        }
        const int bytes = 210;
        for (int i = 0, p = 0; i < dst.Length; i += 256, p += bytes)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            var block = src.Slice(p, bytes);
            var values = dst.Slice(i, 256);
            Decode6(block, values, simd);
        }
        ct.ThrowIfCancellationRequested();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Scale(ReadOnlySpan<byte> bytes)
    {
#if NET11_0_OR_GREATER
        // The .NET 11 JIT lowers the Half conversion to a hardware conversion
        // on supported CPUs, including subnormals.
        return (float)BinaryPrimitives.ReadHalfLittleEndian(bytes);
#else
        int bits = BinaryPrimitives.ReadUInt16LittleEndian(bytes);
        int magnitude = bits & 0x7fff;
        // Most Q6_K vocabulary scales are subnormal Halfs. Their exact
        // FP32 value is a signed ten-bit integer times 2^-24, including -0.
        if (magnitude < 0x400)
        {
            const float unit = 1f / 16777216;
            return magnitude * ((bits & 0x8000) == 0 ? unit : -unit);
        }
        return magnitude < 0x7c00
            ? BitConverter.Int32BitsToSingle(((bits & 0x8000) << 16) | ((magnitude << 13) + 0x38000000))
            : (float)BitConverter.UInt16BitsToHalf((ushort)bits);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void DotPair(ReadOnlySpan<byte> src, ReadOnlySpan<float> input,
        Span<float> target, int stride, CancellationToken ct)
    {
        Vector256<float> a = default, b = default;
        fixed (byte* start = src)
        for (int i = 0, p = 0; p < stride; i += 256, p += 144)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            GetScales(src.Slice(p, 144), out var da, out var ma);
            GetScales(src.Slice(p + stride, 144), out var db, out var mb);
            for (int g = 0; g < 8; g += 2)
            {
                ref float x = ref MemoryMarshal.GetReference(input.Slice(i + g * 32, 64));
                byte* codes = start + p + 16 + g * 16;
                var left = Avx.LoadVector256(codes);
                var right = Avx.LoadVector256(codes + stride);
                a = DotGroup(left, da, ma, g, ref x, a);
                b = DotGroup(right, db, mb, g, ref x, b);
                ref float y = ref Unsafe.Add(ref x, 32);
                a = DotGroup(Avx2.ShiftRightLogical(left.AsUInt16(), 4).AsByte(), da, ma, g + 1, ref y, a);
                b = DotGroup(Avx2.ShiftRightLogical(right.AsUInt16(), 4).AsByte(), db, mb, g + 1, ref y, b);
            }
        }
        target[0] = Sum(a);
        target[1] = Sum(b);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void GetScales(ReadOnlySpan<byte> block, out Vector256<float> d, out Vector256<float> m)
    {
        uint scales = BinaryPrimitives.ReadUInt32LittleEndian(block[4..]);
        uint mins = BinaryPrimitives.ReadUInt32LittleEndian(block[8..]);
        uint high = BinaryPrimitives.ReadUInt32LittleEndian(block[12..]);
        d = ExpandFactors(scales, high, Scale(block));
        m = ExpandFactors(mins, high >> 4, Scale(block[2..]));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> DotGroup(Vector256<byte> values, Vector256<float> scales,
        Vector256<float> offsets, int g, ref float row, Vector256<float> sum)
    {
        var scale = Avx2.PermuteVar8x32(scales, Vector256.Create(g));
        var offset = Avx2.PermuteVar8x32(offsets, Vector256.Create(g));
        values &= Vector256.Create((byte)15);
        var a = Fma.MultiplySubtract(Expand(values.GetLower()), scale, offset);
        var b = Fma.MultiplySubtract(Expand(Upper(values.GetLower())), scale, offset);
        var c = Fma.MultiplySubtract(Expand(values.GetUpper()), scale, offset);
        var d = Fma.MultiplySubtract(Expand(Upper(values.GetUpper())), scale, offset);
        sum = Fma.MultiplyAdd(a, Vector256.LoadUnsafe(ref row), sum);
        sum = Fma.MultiplyAdd(b, Vector256.LoadUnsafe(ref row, 8), sum);
        sum = Fma.MultiplyAdd(c, Vector256.LoadUnsafe(ref row, 16), sum);
        return Fma.MultiplyAdd(d, Vector256.LoadUnsafe(ref row, 24), sum);
    }

    // Reconstruct all eight 6-bit scales and offsets together. Each pair
    // shares 32 packed bytes, so widen each byte once for both nibbles.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void Decode4(ReadOnlySpan<byte> src, Span<float> dst, CancellationToken ct)
    {
        fixed (byte* start = src)
        for (int i = 0, p = 0; p < src.Length; i += 256, p += 144)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            GetScales(src.Slice(p, 144), out var d, out var m);
            byte* codes = start + p + 16;
            ref float target = ref dst[i];
            ExpandGroup(codes, ref target, d, m, 0);
            ExpandGroup(codes + 32, ref Unsafe.Add(ref target, 64), d, m, 2);
            ExpandGroup(codes + 64, ref Unsafe.Add(ref target, 128), d, m, 4);
            ExpandGroup(codes + 96, ref Unsafe.Add(ref target, 192), d, m, 6);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void ExpandGroup(byte* codes, ref float target, Vector256<float> d, Vector256<float> m, int g)
    {
        var d0 = Avx2.PermuteVar8x32(d, Vector256.Create(g));
        var d1 = Avx2.PermuteVar8x32(d, Vector256.Create(g + 1));
        var m0 = Avx2.PermuteVar8x32(m, Vector256.Create(g));
        var m1 = Avx2.PermuteVar8x32(m, Vector256.Create(g + 1));
        ExpandPair(codes, ref target, d0, d1, m0, m1);
        ExpandPair(codes + 8, ref Unsafe.Add(ref target, 8), d0, d1, m0, m1);
        ExpandPair(codes + 16, ref Unsafe.Add(ref target, 16), d0, d1, m0, m1);
        ExpandPair(codes + 24, ref Unsafe.Add(ref target, 24), d0, d1, m0, m1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void ExpandPair(byte* codes, ref float target, Vector256<float> d0, Vector256<float> d1,
        Vector256<float> m0, Vector256<float> m1)
    {
        var packed = Avx2.ConvertToVector256Int32(codes);
        var lo = Avx.ConvertToVector256Single(packed & Vector256.Create(15));
        var hi = Avx.ConvertToVector256Single(Avx2.ShiftRightLogical(packed, 4));
        // A Half times a 6-bit factor and a 4-bit code fits in 21 significant bits.
        // The product is exact in FP32, so fusion preserves the rounding of the subtraction.
        Fma.MultiplySubtract(lo, d0, m0).StoreUnsafe(ref target);
        Fma.MultiplySubtract(hi, d1, m1).StoreUnsafe(ref target, 32);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ExpandFactors(uint low, uint high, float multiplier)
    {
        uint upper = ((low >> 2) & 0x30303030u) | (high & 0x0f0f0f0fu);
        var packed = Vector128.CreateScalar((low & 0x3f3f3f3fu) | ((ulong)upper << 32));
        return Expand(packed.AsByte()) * multiplier;
    }

    private readonly struct Scalar;

    private readonly struct Panel;
    private readonly struct Dot;

    // The same unpack and scale operations feed either a reusable four-column
    // panel or a single FP32 accumulator, specialized at JIT time.
    private static Vector256<float> Project4<T>(ReadOnlySpan<byte> src, Span<float> dst,
        ReadOnlySpan<float> input, CancellationToken ct) where T : struct
    {
        Vector256<float> sum = default;
        for (int i = 0, p = 0; p < src.Length; i += 256, p += 144)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            var block = src.Slice(p, 144);
            float d = Scale(block), m = Scale(block[2..]);
            var scales = block[4..16];
            for (int g = 0; g < 8; g++)
            {
                // The upper two bits of the first eight bytes complete groups 4..7.
                int sc = g < 4 ? scales[g] & 63 : (scales[g + 4] & 15) | ((scales[g - 4] >> 6) << 4);
                int min = g < 4 ? scales[g + 4] & 63 : (scales[g + 4] >> 4) | ((scales[g] >> 6) << 4);
                float scale = d * sc, offset = m * min;
                var q = block.Slice(16 + (g >> 1) * 32, 32);
                if (typeof(T) != typeof(Scalar))
                {
                    var codes = Vector256.Create(q);
                    if ((g & 1) != 0) codes = Avx2.ShiftRightLogical(codes.AsUInt16(), 4).AsByte();
                    codes &= Vector256.Create((byte)15);
                    var s = Vector256.Create(scale);
                    var z = Vector256.Create(offset);
                    var a = Expand(codes.GetLower()) * s - z;
                    var b = Expand(Upper(codes.GetLower())) * s - z;
                    var c = Expand(codes.GetUpper()) * s - z;
                    var e = Expand(Upper(codes.GetUpper())) * s - z;
                    if (typeof(T) == typeof(Dot))
                    {
                        var x = input.Slice(i + g * 32, 32);
                        sum = Fma.MultiplyAdd(a, Vector256.Create(x), sum);
                        sum = Fma.MultiplyAdd(b, Vector256.Create(x[8..]), sum);
                        sum = Fma.MultiplyAdd(c, Vector256.Create(x[16..]), sum);
                        sum = Fma.MultiplyAdd(e, Vector256.Create(x[24..]), sum);
                    }
                    else
                    {
                        var target = dst.Slice(i + g * 32, 32);
                        a.CopyTo(target);
                        b.CopyTo(target[8..]);
                        c.CopyTo(target[16..]);
                        e.CopyTo(target[24..]);
                    }
                }
                else for (int k = 0; k < 32; k++)
                    dst[i + g * 32 + k] = scale * ((q[k] >> (4 * (g & 1))) & 15) - offset;
            }
        }
        return sum;
    }

    private static void Decode6(ReadOnlySpan<byte> block, Span<float> dst, bool simd)
    {
        float d = Scale(block[208..]);
        if (simd)
        {
            var scales = Vector128.Create(block[192..]);
            // Decode receives a checked 210-byte block and 256 output floats.
            // Each half uses 64 low bytes, 32 high bytes and 128 floats.
            ref byte data = ref MemoryMarshal.GetReference(block);
            ref float output = ref MemoryMarshal.GetReference(dst);
            DecodeHalf6(ref data, ref Unsafe.Add(ref data, 128), Expand(scales) * d, ref output);
            DecodeHalf6(ref Unsafe.Add(ref data, 64), ref Unsafe.Add(ref data, 160), Expand(Upper(scales)) * d, ref Unsafe.Add(ref output, 128));
            return;
        }
        for (int g = 0; g < 8; g++)
        {
            // Two halves of 128 codes. Each high byte contributes to four groups.
            int half = g >> 2;
            var lo = block.Slice(half * 64 + (g & 1) * 32, 32);
            var hi = block.Slice(128 + half * 32, 32);
            float a = d * unchecked((sbyte)block[192 + g * 2]);
            float b = d * unchecked((sbyte)block[193 + g * 2]);
            var target = dst.Slice(g * 32, 32);
            for (int k = 0; k < 32; k++)
            {
                int code = ((lo[k] >> ((g & 2) * 2)) & 15) | (((hi[k] >> ((g & 3) * 2)) & 3) << 4);
                target[k] = (k < 16 ? a : b) * (code - 32);
            }
        }
    }

    // The 32 high bytes supply the top two bits of each of four groups.
    // Keep the shift counts constant and read both low-nibble pairs once.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DecodeHalf6(ref byte low, ref byte high, Vector256<float> scales, ref float dst)
    {
        var a = Vector256.LoadUnsafe(ref low);
        var b = Vector256.LoadUnsafe(ref low, 32);
        var h = Vector256.LoadUnsafe(ref high).AsUInt16();
        Expand6(a, Avx2.ShiftLeftLogical(h, 4), scales, 0, ref dst);
        Expand6(b, Avx2.ShiftLeftLogical(h, 2), scales, 2, ref Unsafe.Add(ref dst, 32));
        Expand6(Avx2.ShiftRightLogical(a.AsUInt16(), 4).AsByte(), h, scales, 4, ref Unsafe.Add(ref dst, 64));
        Expand6(Avx2.ShiftRightLogical(b.AsUInt16(), 4).AsByte(), Avx2.ShiftRightLogical(h, 2), scales, 6, ref Unsafe.Add(ref dst, 96));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Expand6(Vector256<byte> low, Vector256<ushort> high, Vector256<float> scales, int group, ref float target)
    {
        var codes = ((low & Vector256.Create((byte)15)) | (high.AsByte() & Vector256.Create((byte)48))) - Vector256.Create((byte)32);
        var a = Avx2.PermuteVar8x32(scales, Vector256.Create(group));
        var b = Avx2.PermuteVar8x32(scales, Vector256.Create(group + 1));
        (Expand(codes.GetLower()) * a).StoreUnsafe(ref target);
        (Expand(Upper(codes.GetLower())) * a).StoreUnsafe(ref target, 8);
        (Expand(codes.GetUpper()) * b).StoreUnsafe(ref target, 16);
        (Expand(Upper(codes.GetUpper())) * b).StoreUnsafe(ref target, 24);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<byte> Upper(Vector128<byte> v) => Sse2.ShiftRightLogical128BitLane(v, 8);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Expand(Vector128<byte> v) =>
        Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(v.AsSByte()));
}
