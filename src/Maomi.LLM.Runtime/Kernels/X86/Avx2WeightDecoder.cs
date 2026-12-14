using System.Buffers.Binary;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Kernels.X86;

/// <summary>Only used after AVX2 selection. Every quantized read stays inside one complete block.</summary>
internal static class Avx2WeightDecoder
{
    internal static ReadOnlySpan<float> Decode(ReadOnlySpan<byte> row, WeightEncoding encoding, int start, Span<float> scratch)
    {
        if (encoding == WeightEncoding.F32)
            return MemoryMarshal.Cast<byte, float>(row.Slice(start * 4, scratch.Length * 4));
        if (encoding == WeightEncoding.F16)
        {
            DecodeHalf(row.Slice(start * 2, scratch.Length * 2), scratch);
            return scratch;
        }

        int bytes = encoding == WeightEncoding.Q8_0 ? 34 : 18;
        ReadOnlySpan<byte> block = row.Slice(start / 32 * bytes, bytes);
        var scale = Vector256.Create((float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(block)));
        ref byte source = ref MemoryMarshal.GetReference(block);
        var first = Vector128.LoadUnsafe(ref source, 2);
        if (encoding == WeightEncoding.Q8_0)
        {
            var second = Vector128.LoadUnsafe(ref source, 18);
            Store(Avx2.ConvertToVector256Int32(first.AsSByte()), scale, scratch);
            Store(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(first, 8).AsSByte()), scale, scratch[8..]);
            Store(Avx2.ConvertToVector256Int32(second.AsSByte()), scale, scratch[16..]);
            Store(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(second, 8).AsSByte()), scale, scratch[24..]);
        }
        else
        {
            var mask = Vector128.Create((byte)15);
            var low = Sse2.And(first, mask);
            var high = Sse2.And(Sse2.ShiftRightLogical(first.AsUInt16(), 4).AsByte(), mask);
            var zero = Vector256.Create(8);
            Store(Avx2.Subtract(Avx2.ConvertToVector256Int32(low), zero), scale, scratch);
            Store(Avx2.Subtract(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(low, 8)), zero), scale, scratch[8..]);
            Store(Avx2.Subtract(Avx2.ConvertToVector256Int32(high), zero), scale, scratch[16..]);
            Store(Avx2.Subtract(Avx2.ConvertToVector256Int32(Sse2.ShiftRightLogical128BitLane(high, 8)), zero), scale, scratch[24..]);
        }
        return scratch;
    }

    private static void Store(Vector256<int> values, Vector256<float> scale, Span<float> destination) =>
        Avx.Multiply(scale, Avx.ConvertToVector256Single(values)).StoreUnsafe(ref MemoryMarshal.GetReference(destination));

    private static void DecodeHalf(ReadOnlySpan<byte> source, Span<float> destination)
    {
        ref byte input = ref MemoryMarshal.GetReference(source);
        ref float output = ref MemoryMarshal.GetReference(destination);
        int i = 0;
        for (; i <= destination.Length - 8; i += 8)
        {
            var half = Avx2.ConvertToVector256Int32(Vector128.LoadUnsafe(ref input, (nuint)(i * 2)).AsUInt16());
            var exponent = Avx2.And(half, Vector256.Create(0x7c00));
            var mantissa = Avx2.And(half, Vector256.Create(0x03ff));
            var sign = Avx2.ShiftLeftLogical(Avx2.And(half, Vector256.Create(0x8000)), 16);
            var normal = Avx2.Add(Avx2.ShiftLeftLogical(Avx2.And(half, Vector256.Create(0x7fff)), 13), Vector256.Create(0x38000000));
            // Subnormal Half values are exact integer multiples of 2^-24 in F32.
            var subnormal = Avx.Multiply(Avx.ConvertToVector256Single(mantissa), Vector256.Create(1f / 16777216));
            var value = Avx.BlendVariable(normal.AsSingle(), subnormal, Avx2.CompareEqual(exponent, Vector256<int>.Zero).AsSingle());
            var special = Avx2.Or(Avx2.ShiftLeftLogical(mantissa, 13), Vector256.Create(0x7f800000));
            // Match the BCL Half->Single conversion: NaNs retain payload/sign and become quiet.
            special = Avx2.Or(special, Avx2.And(Avx2.CompareGreaterThan(mantissa, Vector256<int>.Zero), Vector256.Create(0x400000)));
            value = Avx.BlendVariable(value, special.AsSingle(), Avx2.CompareEqual(exponent, Vector256.Create(0x7c00)).AsSingle());
            Avx2.Or(value.AsInt32(), sign).AsSingle().StoreUnsafe(ref output, (nuint)i);
        }
        for (; i < destination.Length; i++) destination[i] = (float)BitConverter.UInt16BitsToHalf(BinaryPrimitives.ReadUInt16LittleEndian(source.Slice(i * 2, 2)));
    }
}
