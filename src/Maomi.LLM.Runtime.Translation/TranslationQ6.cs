using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Models.Jev.JevOS;

namespace Maomi.LLM.Runtime.Models.Translation;

// A Q6_K block contains two sets of 128 codes. Read each set's 64 low
// bytes and 32 high bytes once. Each group has two signed scale factors.
internal static class TranslationQ6
{
    internal static void Project(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, CancellationToken ct)
    {
        int stride = JevOsQuant.RowBytes(14, input.Length);
        if (input.Length is not (1536 or 2048 or 6144) || (output.Length & 1) != 0 || weights.Length != (long)stride * output.Length)
            throw new ArgumentException("Invalid Q6_K projection.");
        for (int c = 0; c < output.Length; c += 2)
        {
            ct.ThrowIfCancellationRequested();
            Vector256<float> left = default, right = default;
            for (int k = 0, pos = stride * c; k < input.Length; k += 256, pos += 210)
            {
                var l = weights.Slice(pos, 210);
                var r = weights.Slice(pos + stride, 210);
                var dl = Vector256.Create(JevOsQuant.Scale(l[208..]));
                var dr = Vector256.Create(JevOsQuant.Scale(r[208..]));
                for (int half = 0; half < 2; half++)
                {
                    ref float x = ref Unsafe.Add(ref MemoryMarshal.GetReference(input), k + half * 128);
                    left = Group<Dot>(l, half, dl, ref x, left);
                    right = Group<Dot>(r, half, dr, ref x, right);
                }
            }
            output[c] = JevOsQuant.Sum(left);
            output[c + 1] = JevOsQuant.Sum(right);
        }
        ct.ThrowIfCancellationRequested();
    }

    internal static void Decode(ReadOnlySpan<byte> weights, Span<float> output, CancellationToken ct)
    {
        if (output.Length is not (4 * 1536 or 4 * 2048 or 4 * 6144) || weights.Length != output.Length / 256 * 210)
            throw new ArgumentException("Invalid Q6_K panel.");
        for (int k = 0, pos = 0; k < output.Length; k += 256, pos += 210)
        {
            if ((k & 1023) == 0) ct.ThrowIfCancellationRequested();
            var block = weights.Slice(pos, 210);
            var d = Vector256.Create(JevOsQuant.Scale(block[208..]));
            for (int half = 0; half < 2; half++)
                Group<Panel>(block, half, d, ref output[k + half * 128], default);
        }
    }

    private readonly struct Dot;
    private readonly struct Panel;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Group<T>(ReadOnlySpan<byte> block, int half, Vector256<float> d,
        ref float values, Vector256<float> sum) where T : struct
    {
        var a = Vector256.Create(block[(half * 64)..]);
        var b = Vector256.Create(block[(half * 64 + 32)..]);
        var high = Vector256.Create(block[(128 + half * 32)..]).AsUInt16();
        var scales = Vector64.Create(block[(192 + half * 8)..]).AsSByte().ToVector128Unsafe();
        var factors = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(scales)) * d;
        sum = Unpack<T>(a, Avx2.ShiftLeftLogical(high, 4), factors, 0, ref values, sum);
        sum = Unpack<T>(b, Avx2.ShiftLeftLogical(high, 2), factors, 2, ref Unsafe.Add(ref values, 32), sum);
        sum = Unpack<T>(Avx2.ShiftRightLogical(a.AsUInt16(), 4).AsByte(), high, factors, 4, ref Unsafe.Add(ref values, 64), sum);
        return Unpack<T>(Avx2.ShiftRightLogical(b.AsUInt16(), 4).AsByte(), Avx2.ShiftRightLogical(high, 2),
            factors, 6, ref Unsafe.Add(ref values, 96), sum);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Unpack<T>(Vector256<byte> low, Vector256<ushort> top, Vector256<float> factors,
        int index, ref float values, Vector256<float> sum) where T : struct
    {
        var codes = ((low & Vector256.Create((byte)15)) | (top.AsByte() & Vector256.Create((byte)48))) - Vector256.Create((byte)32);
        var a = codes.GetLower();
        var b = codes.GetUpper();
        var left = Avx2.PermuteVar8x32(factors, Vector256.Create(index));
        var right = Avx2.PermuteVar8x32(factors, Vector256.Create(index + 1));
        sum = Apply<T>(Expand(a) * left, ref values, 0, sum);
        sum = Apply<T>(Expand(Sse2.ShiftRightLogical128BitLane(a, 8)) * left, ref values, 8, sum);
        sum = Apply<T>(Expand(b) * right, ref values, 16, sum);
        return Apply<T>(Expand(Sse2.ShiftRightLogical128BitLane(b, 8)) * right, ref values, 24, sum);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Apply<T>(Vector256<float> w, ref float values, nuint offset,
        Vector256<float> sum) where T : struct
    {
        if (typeof(T) == typeof(Dot)) return Fma.MultiplyAdd(w, Vector256.LoadUnsafe(ref values, offset), sum);
        w.StoreUnsafe(ref values, offset);
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Expand(Vector128<byte> v) =>
        Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(v.AsSByte()));
}
