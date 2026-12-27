using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models;

// Only for AVX2/FMA models. Ten explicit fraction bits and a five-bit exponent
// offset from 102 cover the F32 values of the pinned decoders, including 2^-24.
// Both signed zeros use magnitude zero. Verify every inverse before publishing.
internal sealed partial class CompactDecoderProjection(CpuScheduler scheduler, int threads)
    : ParallelProjection(scheduler, threads)
{
    private const int Bias = 102 << 23;

    internal static bool TryPack(ReadOnlySpan<int> bits, Span<ushort> destination, int rows, CancellationToken ct)
    {
        if (rows <= 0 || rows % 4 != 0 || bits.Length % rows != 0 ||
            bits.Length / rows is not (512 or 1024 or 2048 or 4096) || destination.Length != bits.Length + rows)
            throw new ArgumentException("Invalid compact weight storage.");
        int width = bits.Length / rows;
        // Interleave four rows. A four-word trailer indicates whether the tile contains
        // signed zeros, whose exponent correction can be omitted in the common case.
        for (int row = 0; row < rows; row += 4)
        {
            ct.ThrowIfCancellationRequested();
            var tile = destination.Slice(row * (width + 1), 4 * (width + 1));
            var hasZero = Vector256<int>.Zero;
            for (int offset = 0; offset < width; offset += 8)
            for (int lane = 0; lane < 4; lane++)
            {
                int i = (row + lane) * width + offset;
                var raw = Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(bits), (nuint)i);
                var magnitude = raw & Vector256.Create(int.MaxValue);
                var sign = Avx2.ShiftRightLogical(raw, 16) & Vector256.Create(0x8000);
                var fraction = Avx2.ShiftRightLogical(magnitude - Vector256.Create(Bias), 13);
                var code = sign | Avx2.AndNot(Avx2.CompareEqual(magnitude, Vector256<int>.Zero), fraction);
                var packed = Sse41.PackUnsignedSaturate(code.GetLower(), code.GetUpper());
                if (Expand<WithZero>(packed).AsInt32() != raw) return false;
                hasZero |= Avx2.CompareEqual(magnitude, Vector256<int>.Zero);
                packed.StoreUnsafe(ref MemoryMarshal.GetReference(tile), (nuint)(4 * offset + lane * 8));
            }
            tile[^4] = hasZero == Vector256<int>.Zero ? (ushort)0 : (ushort)1;
            tile[^3..].Clear();
        }
        return true;
    }

    private readonly struct WithZero;
    private readonly struct Nonzero;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Expand<T>(Vector128<ushort> packed) where T : struct
    {
        var raw = Avx2.ConvertToVector256Int32(packed.AsInt16());
        var shifted = Avx2.ShiftLeftLogical(raw, 13) & Vector256.Create(unchecked((int)0x8fffffff));
        if (typeof(T) == typeof(Nonzero)) return (shifted + Vector256.Create(Bias)).AsSingle();
        var zero = Avx2.CompareEqual(raw & Vector256.Create(0x7fff), Vector256<int>.Zero);
        return (shifted + Avx2.AndNot(zero, Vector256.Create(Bias))).AsSingle();
    }

    internal void Project(ReadOnlySpan<ushort> weights, ReadOnlySpan<float> input,
        Span<float> output, CancellationToken ct)
    {
        if (input.Length is not (512 or 1024 or 2048 or 4096) || output.Length % 4 != 0 ||
            (input.Length + 1L) * output.Length != weights.Length || input.Overlaps(output) ||
            MemoryMarshal.AsBytes(weights).Overlaps(MemoryMarshal.AsBytes(output)))
            throw new ArgumentException("Invalid compact projection dimensions.");
        var data = MemoryMarshal.AsBytes(weights);
        if (!TryRun(data, input, output, 1, (input.Length + 1) * sizeof(ushort), ct, input.Length == 512 ? 512 * 512 : 1024 * 1024))
            ProjectColumns(data, input, output, 1, output.Length, output.Length, ct);
    }

    protected override void ProjectColumns(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input,
        Span<float> output, int rows, int stride, int count, CancellationToken ct)
    {
        var codes = MemoryMarshal.Cast<byte, ushort>(weights);
        int width = input.Length;
        for (int col = 0; col < count; col += 4)
        {
            if ((col & 31) == 0) ct.ThrowIfCancellationRequested();
            var tile = codes.Slice(col * (width + 1), 4 * (width + 1));
            var result = output.Slice(col, 4);
            if (tile[^4] == 0)
                ProjectTile<Nonzero>(tile, input, result);
            else
                ProjectTile<WithZero>(tile, input, result);
        }
    }

    private static void ProjectTile<T>(ReadOnlySpan<ushort> tile, ReadOnlySpan<float> input, Span<float> output)
        where T : struct
    {
        ref float activation = ref MemoryMarshal.GetReference(input);
        ref ushort row = ref MemoryMarshal.GetReference(tile);
        Vector256<float> a = default, b = default, c = default, d = default;
        for (int k = 0; k < input.Length; k += 8)
        {
            var x = Vector256.LoadUnsafe(ref activation, (nuint)k);
            nuint offset = (nuint)k * 4;
            a = Fma.MultiplyAdd(Expand<T>(Vector128.LoadUnsafe(ref row, offset)), x, a);
            b = Fma.MultiplyAdd(Expand<T>(Vector128.LoadUnsafe(ref row, offset + 8)), x, b);
            c = Fma.MultiplyAdd(Expand<T>(Vector128.LoadUnsafe(ref row, offset + 16)), x, c);
            d = Fma.MultiplyAdd(Expand<T>(Vector128.LoadUnsafe(ref row, offset + 24)), x, d);
        }
        Sum(a, b, c, d).CopyTo(output);
    }

    // Transpose four independent results so each lane follows MappedLinear's 0..7 sum order.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Sum(Vector256<float> a, Vector256<float> b, Vector256<float> c, Vector256<float> d)
    {
        var abLow = Avx.UnpackLow(a, b);
        var abHigh = Avx.UnpackHigh(a, b);
        var cdLow = Avx.UnpackLow(c, d);
        var cdHigh = Avx.UnpackHigh(c, d);
        var lane04 = Avx.Shuffle(abLow, cdLow, 0x44);
        var lane15 = Avx.Shuffle(abLow, cdLow, 0xee);
        var lane26 = Avx.Shuffle(abHigh, cdHigh, 0x44);
        var lane37 = Avx.Shuffle(abHigh, cdHigh, 0xee);
        return Vector128<float>.Zero + lane04.GetLower() + lane15.GetLower() + lane26.GetLower() + lane37.GetLower()
            + lane04.GetUpper() + lane15.GetUpper() + lane26.GetUpper() + lane37.GetUpper();
    }
}
