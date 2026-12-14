using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Models.Jev.JevOS;

namespace Maomi.LLM.Runtime.Models.Translation;

internal static class TranslationQ4
{
    // The caller verifies AVX2/FMA and non-overlapping storage.
    internal static unsafe void Project(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, CancellationToken ct)
    {
        int bytes = input.Length / 256 * 144;
        if (input.Length is not (1536 or 2048 or 6144) || (output.Length & 1) != 0 || weights.Length != (long)bytes * output.Length)
            throw new ArgumentException("Invalid Q4_K extent.");
        // Interleave two independent columns. Each keeps the original eight
        // accumulator lanes and input order, including the final reduction.
        fixed (byte* start = weights)
        {
            for (int col = 0; col < output.Length; col += 2)
            {
                ct.ThrowIfCancellationRequested();
                byte* w = start + col * bytes;
                Vector256<float> left = default, right = default;
                for (int p = 0, k = 0; p < bytes; p += 144, k += 256)
                {
                    Parameters(w + p, out var d0, out var m0);
                    Parameters(w + p + bytes, out var d1, out var m1);
                    for (int g = 0; g < 8; g += 2)
                    {
                        ref float x = ref Unsafe.Add(ref MemoryMarshal.GetReference(input), k + 32 * g);
                        byte* src = w + p + 16 + 16 * g;
                        left = Pair<Dot>(src, d0, m0, g, ref x, left);
                        right = Pair<Dot>(src + bytes, d1, m1, g, ref x, right);
                    }
                }
                output[col] = JevOsQuant.Sum(left);
                output[col + 1] = JevOsQuant.Sum(right);
            }
        }
        ct.ThrowIfCancellationRequested();
    }

    internal static unsafe void Decode(ReadOnlySpan<byte> weights, Span<float> output, CancellationToken ct)
    {
        if (output.Length is not (4 * 1536 or 4 * 2048 or 4 * 6144) || weights.Length != output.Length / 256 * 144)
            throw new ArgumentException("Invalid Q4_K panel.");
        fixed (byte* start = weights)
        for (int p = 0, k = 0; p < weights.Length; p += 144, k += 256)
        {
            if ((k & 1023) == 0) ct.ThrowIfCancellationRequested();
            Parameters(start + p, out var d, out var m);
            for (int g = 0; g < 8; g += 2)
            {
                ref float y = ref Unsafe.Add(ref MemoryMarshal.GetReference(output), k + 32 * g);
                Pair<Panel>(start + p + 16 + 16 * g, d, m, g, ref y, default);
            }
        }
    }

    private readonly struct Dot;
    private readonly struct Panel;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void Parameters(byte* src, out Vector256<float> factors, out Vector256<float> offsets)
    {
        var block = new ReadOnlySpan<byte>(src, 16);
        float d = JevOsQuant.Scale(block), m = JevOsQuant.Scale(block[2..]);
        uint a = BinaryPrimitives.ReadUInt32LittleEndian(block[4..]);
        uint b = BinaryPrimitives.ReadUInt32LittleEndian(block[8..]);
        uint c = BinaryPrimitives.ReadUInt32LittleEndian(block[12..]);
        // Supply the high two bits of groups 4..7 from the first eight bytes.
        const uint low = 0x0f0f0f0f, high = 0x30303030, six = low | high;
        ulong scales = (a & six) | ((ulong)((c & low) | ((a >> 2) & high)) << 32);
        ulong mins = (b & six) | ((ulong)(((c >> 4) & low) | ((b >> 2) & high)) << 32);
        factors = Expand(Vector128.CreateScalarUnsafe(scales).AsByte()) * d;
        offsets = Expand(Vector128.CreateScalarUnsafe(mins).AsByte()) * m;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<float> Pair<T>(byte* src, Vector256<float> factors, Vector256<float> offsets,
        int g, ref float values, Vector256<float> sum) where T : struct
    {
        // The four pairs at offsets 16, 48, 80 and 112 read exactly 32 bytes
        // each. Widen once and reuse each byte for its low and high nibbles.
        var a0 = Avx2.ConvertToVector256Int32(src);
        var a1 = Avx2.ConvertToVector256Int32(src + 8);
        var a2 = Avx2.ConvertToVector256Int32(src + 16);
        var a3 = Avx2.ConvertToVector256Int32(src + 24);
        var scale = Avx2.PermuteVar8x32(factors, Vector256.Create(g));
        var min = Avx2.PermuteVar8x32(offsets, Vector256.Create(g));
        var mask = Vector256.Create(15);
        sum = Apply<T>(a0 & mask, scale, min, ref values, 0, sum);
        sum = Apply<T>(a1 & mask, scale, min, ref values, 8, sum);
        sum = Apply<T>(a2 & mask, scale, min, ref values, 16, sum);
        sum = Apply<T>(a3 & mask, scale, min, ref values, 24, sum);
        scale = Avx2.PermuteVar8x32(factors, Vector256.Create(g + 1));
        min = Avx2.PermuteVar8x32(offsets, Vector256.Create(g + 1));
        sum = Apply<T>(Avx2.ShiftRightLogical(a0, 4), scale, min, ref values, 32, sum);
        sum = Apply<T>(Avx2.ShiftRightLogical(a1, 4), scale, min, ref values, 40, sum);
        sum = Apply<T>(Avx2.ShiftRightLogical(a2, 4), scale, min, ref values, 48, sum);
        sum = Apply<T>(Avx2.ShiftRightLogical(a3, 4), scale, min, ref values, 56, sum);
        return sum;
    }

    // A finite Half base times a six-bit scale and four-bit code fits exactly in FP32.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Apply<T>(Vector256<int> codes, Vector256<float> d, Vector256<float> m,
        ref float values, nuint offset, Vector256<float> sum) where T : struct
    {
        var w = Fma.MultiplySubtract(Avx.ConvertToVector256Single(codes), d, m);
        if (typeof(T) == typeof(Dot)) return Fma.MultiplyAdd(w, Vector256.LoadUnsafe(ref values, offset), sum);
        w.StoreUnsafe(ref values, offset);
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Expand(Vector128<byte> codes) =>
        Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(codes));
}
