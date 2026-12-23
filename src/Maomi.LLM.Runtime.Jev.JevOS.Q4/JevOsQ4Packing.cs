using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

// A packed group contains eight 4-code vectors across eight output columns,
// then the scale and minimum vectors. Each pair of groups shares 32 GGUF bytes.
internal static class JevOsQ4Packing
{
    private const int BlockBytes = 144;
    internal const int GroupBytes = 320;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static unsafe void Pack(ReadOnlySpan<byte> weights, Span<byte> packed, int width, CancellationToken ct)
    {
        if (!Avx2.IsSupported) throw new PlatformNotSupportedException("Q4_K packing requires AVX2.");
        if (width is not (1536 or 2048 or 4608) || weights.Length != 8 * (width / 256) * BlockBytes ||
            packed.Length < width / 32 * GroupBytes || weights.Overlaps(packed))
            throw new ArgumentException("Invalid Q4_K packing buffers.");

        int stride = weights.Length / 8;
        fixed (byte* source = weights, target = packed)
        {
            for (int block = 0; block < width / 256; block++)
            {
                ct.ThrowIfCancellationRequested();
                byte* input = source + block * BlockBytes;
                byte* output = target + block * 8 * GroupBytes;
                PackFactors(input, stride, output);
                for (int pair = 0; pair < 4; pair++)
                    PackCodes(input + 16 + pair * 32, stride, output + pair * 2 * GroupBytes);
            }
        }
    }

    // Transpose four columns per 128-bit lane. Each result holds the
    // corresponding 32-bit word from columns 0..3 and 4..7.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void PackFactors(byte* input, int stride, byte* output)
    {
        var a = LoadHeaders(input, stride);
        var b = LoadHeaders(input + stride, stride);
        var c = LoadHeaders(input + 2 * stride, stride);
        var d = LoadHeaders(input + 3 * stride, stride);
        var ab = Avx2.UnpackLow(a, b).AsUInt64();
        var cd = Avx2.UnpackLow(c, d).AsUInt64();
        var halfs = Avx2.UnpackLow(ab, cd).AsUInt32();
        var scales = Avx2.UnpackHigh(ab, cd).AsUInt32();
        ab = Avx2.UnpackHigh(a, b).AsUInt64();
        cd = Avx2.UnpackHigh(c, d).AsUInt64();
        var mins = Avx2.UnpackLow(ab, cd).AsUInt32();
        var high = Avx2.UnpackHigh(ab, cd).AsUInt32();
        StoreFactors(output + 256, scales, high, ExpandHalf(halfs));
        StoreFactors(output + 288, mins, Avx2.ShiftRightLogical(high, 4), ExpandHalf(Avx2.ShiftRightLogical(halfs, 16)));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<uint> LoadHeaders(byte* input, int stride)
        => Vector256.Create(Sse2.LoadVector128(input), Sse2.LoadVector128(input + 4 * stride)).AsUInt32();

    // Convert the low Half of each lane without relying on F16C or on the
    // processor's treatment of subnormal FP32 inputs.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> ExpandHalf(Vector256<uint> bits)
    {
        var magnitude = bits & Vector256.Create(0x7fffu);
        var sign = Avx2.ShiftLeftLogical(bits, 16) & Vector256.Create(0x80000000u);
        var normal = Avx2.ShiftLeftLogical(magnitude, 13) + Vector256.Create(0x38000000u);
        var special = Avx2.CompareGreaterThan(magnitude.AsInt32(), Vector256.Create(0x7bff)).AsUInt32();
        normal += special & Vector256.Create(0x38000000u);
        var small = Avx.ConvertToVector256Single(magnitude.AsInt32()) * (1f / 16777216f);
        var subnormal = Avx2.CompareGreaterThan(Vector256.Create(0x400), magnitude.AsInt32()).AsUInt32();
        return (Vector256.ConditionalSelect(subnormal, small.AsUInt32(), normal) | sign).AsSingle();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StoreFactors(byte* dest, Vector256<uint> low, Vector256<uint> high, Vector256<float> scale)
    {
        var upper = (Avx2.ShiftRightLogical(low, 2) & Vector256.Create(0x30303030u)) |
            (high & Vector256.Create(0x0f0f0f0fu));
        StoreFour(dest, low, scale);
        StoreFour(dest + 4 * GroupBytes, upper, scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StoreFour(byte* dest, Vector256<uint> bytes, Vector256<float> scale)
    {
        var mask = Vector256.Create(63u);
        Avx.Store((float*)dest, Avx.ConvertToVector256Single((bytes & mask).AsInt32()) * scale);
        Avx.Store((float*)(dest + GroupBytes), Avx.ConvertToVector256Single((Avx2.ShiftRightLogical(bytes, 8) & mask).AsInt32()) * scale);
        Avx.Store((float*)(dest + 2 * GroupBytes), Avx.ConvertToVector256Single((Avx2.ShiftRightLogical(bytes, 16) & mask).AsInt32()) * scale);
        Avx.Store((float*)(dest + 3 * GroupBytes), Avx.ConvertToVector256Single((Avx2.ShiftRightLogical(bytes, 24) & mask).AsInt32()) * scale);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void PackCodes(byte* input, int stride, byte* output)
    {
        // Transpose packed nibbles once, then split them into consecutive groups.
        var a = Avx.LoadVector256(input).AsUInt32();
        var b = Avx.LoadVector256(input + stride).AsUInt32();
        var c = Avx.LoadVector256(input + 2 * stride).AsUInt32();
        var d = Avx.LoadVector256(input + 3 * stride).AsUInt32();
        var e = Avx.LoadVector256(input + 4 * stride).AsUInt32();
        var f = Avx.LoadVector256(input + 5 * stride).AsUInt32();
        var g = Avx.LoadVector256(input + 6 * stride).AsUInt32();
        var h = Avx.LoadVector256(input + 7 * stride).AsUInt32();
        TransposePairs(output, Avx2.UnpackLow(a, b), Avx2.UnpackLow(c, d), Avx2.UnpackLow(e, f), Avx2.UnpackLow(g, h));
        TransposePairs(output + 64, Avx2.UnpackHigh(a, b), Avx2.UnpackHigh(c, d), Avx2.UnpackHigh(e, f), Avx2.UnpackHigh(g, h));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void TransposePairs(byte* dest, Vector256<uint> ab, Vector256<uint> cd,
        Vector256<uint> ef, Vector256<uint> gh)
    {
        var left = Avx2.UnpackLow(ab.AsUInt64(), cd.AsUInt64());
        var right = Avx2.UnpackLow(ef.AsUInt64(), gh.AsUInt64());
        StoreCodes(dest, Avx2.Permute2x128(left, right, 0x20).AsByte());
        StoreCodes(dest + 128, Avx2.Permute2x128(left, right, 0x31).AsByte());
        left = Avx2.UnpackHigh(ab.AsUInt64(), cd.AsUInt64());
        right = Avx2.UnpackHigh(ef.AsUInt64(), gh.AsUInt64());
        StoreCodes(dest + 32, Avx2.Permute2x128(left, right, 0x20).AsByte());
        StoreCodes(dest + 160, Avx2.Permute2x128(left, right, 0x31).AsByte());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StoreCodes(byte* dest, Vector256<byte> codes)
    {
        var mask = Vector256.Create((byte)15);
        Avx.Store(dest, codes & mask);
        Avx.Store(dest + GroupBytes, Avx2.ShiftRightLogical(codes.AsUInt16(), 4).AsByte() & mask);
    }
}
