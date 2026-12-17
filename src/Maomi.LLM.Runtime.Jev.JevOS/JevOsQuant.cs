using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

#if JEVOS_V5
namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
namespace Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

internal static class JevOsQuant
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Sum(Vector256<float> v) =>
        0f + v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];

    internal static bool TrySingle(CpuKernelDispatch cpu, uint type, ReadOnlySpan<byte> weights,
        ReadOnlySpan<float> input, Span<float> output, int columns, CancellationToken ct)
    {
        if (type == 8) return JevOsQ8.TrySingle(cpu, weights, input, output, columns, ct);
        if (type != 12 || cpu.Mode != CpuKernelMode.Avx2 || !cpu.UsesFma ||
            !Avx2.IsSupported || !Fma.IsSupported) return false;
        int stride = RowBytes(type, input.Length);
        if (columns < 1 || stride == 0 || weights.Length != (long)columns * stride || output.Length < columns ||
            input.Overlaps(output) || weights.Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid Q4_K single-row storage.");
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
        8 when width % 32 == 0 => checked(width / 32 * 34),
        12 when width % 256 == 0 => checked(width / 256 * 144),
        14 when width % 256 == 0 => checked(width / 256 * 210),
        _ => throw new ArgumentException("Invalid JevOS quantized row.")
    };

    internal static void Decode(CpuKernelDispatch cpu, uint type, ReadOnlySpan<byte> src, Span<float> dst, CancellationToken ct)
    {
        if (type == 8) { JevOsQ8.Decode(cpu, src, dst, ct); return; }
        if (src.Length != RowBytes(type, dst.Length) || src.Overlaps(MemoryMarshal.AsBytes(dst)))
            throw new ArgumentException("Invalid K-quant storage.");
        bool simd = cpu.Mode == CpuKernelMode.Avx2 && Avx2.IsSupported;
        if (type == 12)
        {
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
        for (int g = 0; g < 8; g++)
        {
            // Two halves of 128 codes. Each high byte contributes to four groups.
            int half = g >> 2;
            var lo = block.Slice(half * 64 + (g & 1) * 32, 32);
            var hi = block.Slice(128 + half * 32, 32);
            float a = d * unchecked((sbyte)block[192 + g * 2]);
            float b = d * unchecked((sbyte)block[193 + g * 2]);
            var target = dst.Slice(g * 32, 32);
            if (simd)
            {
                var low = Vector256.Create(lo);
                if ((g & 2) != 0) low = Avx2.ShiftRightLogical(low.AsUInt16(), 4).AsByte();
                var high = Vector256.Create(hi).AsUInt16();
                var top = (g & 3) switch
                {
                    0 => Avx2.ShiftLeftLogical(high, 4),
                    1 => Avx2.ShiftLeftLogical(high, 2),
                    2 => high,
                    _ => Avx2.ShiftRightLogical(high, 2)
                };
                var codes = ((low & Vector256.Create((byte)15)) | (top.AsByte() & Vector256.Create((byte)48))) - Vector256.Create((byte)32);
                (Expand(codes.GetLower()) * a).CopyTo(target);
                (Expand(Upper(codes.GetLower())) * a).CopyTo(target[8..]);
                (Expand(codes.GetUpper()) * b).CopyTo(target[16..]);
                (Expand(Upper(codes.GetUpper())) * b).CopyTo(target[24..]);
            }
            else for (int k = 0; k < 32; k++)
            {
                int code = ((lo[k] >> ((g & 2) * 2)) & 15) | (((hi[k] >> ((g & 3) * 2)) & 3) << 4);
                target[k] = (k < 16 ? a : b) * (code - 32);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<byte> Upper(Vector128<byte> v) => Sse2.ShiftRightLogical128BitLane(v, 8);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Expand(Vector128<byte> v) =>
        Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(v.AsSByte()));
}
