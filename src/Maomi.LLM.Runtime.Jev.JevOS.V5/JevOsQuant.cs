using System.Buffers.Binary;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal static class JevOsQuant
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Sum(Vector256<float> v) =>
        0f + v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];

    internal static int RowBytes(int width)
    {
        if (width % 32 != 0) throw new ArgumentException("Invalid Q8_0 row.");
        return checked(width / 32 * 34);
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
        // Some block scales are subnormal Halfs. Their exact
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
}
