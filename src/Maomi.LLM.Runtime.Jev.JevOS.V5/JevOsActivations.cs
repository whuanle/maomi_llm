using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal static class JevOsActivations
{
    // Signed bytes in input order, followed by the FP32 scale and the integer
    // correction for the +128 shift on each signed Q8_0 weight.
    internal const int GroupBytes = 40;

    internal static ReadOnlySpan<float> Encode(ReadOnlySpan<float> input, Span<float> buffer, CancellationToken ct)
    {
        var encoded = buffer[..(input.Length / 32 * GroupBytes / sizeof(float))];
        Pack(input, MemoryMarshal.AsBytes(encoded), ct);
        return encoded;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Pack(ReadOnlySpan<float> input, Span<byte> packed, CancellationToken ct)
    {
        // In-place packing is safe only at the same start address. Each iteration
        // reads all 128 bytes before it writes the compressed 40-byte group.
        if (input.Length % 32 != 0 || packed.Length < input.Length / 32 * (long)GroupBytes ||
            (MemoryMarshal.AsBytes(input).Overlaps(packed, out int offsetBytes) && offsetBytes != 0))
            throw new ArgumentException("Invalid JevOS Q8 activation buffers.");

        ref float source = ref MemoryMarshal.GetReference(input);
        ref byte target = ref MemoryMarshal.GetReference(packed);
        for (int i = 0, offset = 0; i < input.Length; i += 32, offset += GroupBytes)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            var a = Vector256.LoadUnsafe(ref source, (nuint)i);
            var b = Vector256.LoadUnsafe(ref source, (nuint)i + 8);
            var c = Vector256.LoadUnsafe(ref source, (nuint)i + 16);
            var d = Vector256.LoadUnsafe(ref source, (nuint)i + 24);

            // Integer magnitude comparisons preserve NaNs in any lane.
            var ab = Avx2.Max(Vector256.Abs(a).AsInt32(), Vector256.Abs(b).AsInt32());
            var cd = Avx2.Max(Vector256.Abs(c).AsInt32(), Vector256.Abs(d).AsInt32());
            var max = Avx2.Max(ab, cd);
            var half = Sse41.Max(max.GetLower(), max.GetUpper());
            half = Sse41.Max(half, Sse2.Shuffle(half, 0x4e));
            half = Sse41.Max(half, Sse2.Shuffle(half, 0xb1));
            float magnitude = half.AsSingle().ToScalar();
            if (!float.IsFinite(magnitude)) throw Nonfinite();

            int correction = 0;
            float scale = magnitude / 127f;
            ref byte group = ref Unsafe.Add(ref target, offset);
            if (scale == 0f)
            {
                // An underflowed scale cannot represent a nonzero product.
                Vector256<byte>.Zero.StoreUnsafe(ref group);
            }
            else
            {
                var divisor = Vector256.Create(scale);
                var first = Avx2.PackSignedSaturate(Quantize(a, divisor), Quantize(b, divisor));
                var last = Avx2.PackSignedSaturate(Quantize(c, divisor), Quantize(d, divisor));
                var bytes = Avx2.PackSignedSaturate(first, last);
                var pairs = Avx2.MultiplyAddAdjacent(Vector256.Create((byte)1), bytes);
                int total = Vector256.Sum(Avx2.MultiplyAddAdjacent(pairs, Vector256.Create((short)1)));
                correction = -128 * total;
                // Both packs work on independent 128-bit halves.
                Avx2.PermuteVar8x32(bytes.AsInt32(), Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7))
                    .AsByte().StoreUnsafe(ref group);
            }
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref group, 32), scale);
            Unsafe.WriteUnaligned(ref Unsafe.Add(ref group, 36), correction);
        }
        ct.ThrowIfCancellationRequested();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> Quantize(Vector256<float> values, Vector256<float> scale)
    {
        // Division avoids reciprocal overflow on subnormal scales. A rounded
        // subnormal scale can yield values below -127 before saturation.
        var rounded = Avx.ConvertToVector256Int32(values / scale);
        return Avx2.Max(rounded, Vector256.Create(-127));
    }

    private static EngineException Nonfinite() =>
        new(EngineError.InvalidModelSchema, "Nonfinite model computation.", "weights");
}
