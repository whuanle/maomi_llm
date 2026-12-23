#if NET10_0_OR_GREATER
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Translation.QingYi;

internal sealed partial class Linear
{
    // The loader owns the verified file image exclusively. Within each 16-output panel,
    // each consecutive 64 bytes contains four coefficients for each of the 16 outputs.
    private static int[] Pack(Span<byte> data, int stride)
    {
        var correction = new int[data.Length / stride];
        var words = MemoryMarshal.Cast<byte, int>(data);
        int groups = stride / 4;
        Span<int> scratch = stackalloc int[16 * groups];
        for (int col = 0; col < correction.Length; col += 16)
        {
            var panel = words.Slice(col * groups, scratch.Length);
            panel.CopyTo(scratch);
            var lo = Vector256<int>.Zero;
            var hi = lo;
            for (int k = 0; k < groups; k++)
            {
                var block = panel.Slice(k * 16, 16);
                for (int j = 0; j < 16; j++) block[j] = scratch[j * groups + k];
                ref int first = ref MemoryMarshal.GetReference(block);
                var ones = Vector256.Create((byte)1);
                lo = AvxVnni.MultiplyWideningAndAdd(lo, ones, Vector256.LoadUnsafe(ref first).AsSByte());
                hi = AvxVnni.MultiplyWideningAndAdd(hi, ones, Vector256.LoadUnsafe(ref first, 8).AsSByte());
            }
            (lo * -128).CopyTo(correction, col);
            (hi * -128).CopyTo(correction, col + 8);
        }
        return correction;
    }

    private void EmbedPacked(int id, ReadOnlySpan<float> position, Span<float> output)
    {
        var panel = MemoryMarshal.Cast<byte, sbyte>(data.Span.Slice((id & ~15) * width, 16 * width));
        float scale = MathF.Sqrt(width) / scales[id];
        int index = (id & 15) * 4;
        for (int i = 0; i < width; i += 4, index += 64)
            for (int j = 0; j < 4; j++)
                output[i + j] = panel[index + j] * scale + position[i + j];
    }

    // VPDPBUSD takes unsigned activations. Shifting by 128 is cancelled by the
    // per-output correction. Even 3072 * 255 * 128 fits comfortably in Int32.
    private static float Quantize(ReadOnlySpan<float> input, Span<byte> result)
    {
        ref float src = ref MemoryMarshal.GetReference(input);
        var max = Vector256<float>.Zero;
        for (nuint i = 0; i < (nuint)input.Length; i += 8)
            max = Avx.Max(max, Vector256.Abs(Vector256.LoadUnsafe(ref src, i)));
        float largest = 0;
        for (int i = 0; i < 8; i++) largest = Math.Max(largest, max.GetElement(i));
        float multiplier = largest == 0 ? 1 : 127f / largest;
        var scale = Vector256.Create(multiplier);
        ref byte dst = ref MemoryMarshal.GetReference(result);
        for (nuint i = 0; i < (nuint)input.Length; i += 8)
        {
            var rounded = Avx.RoundToNearestInteger(Vector256.LoadUnsafe(ref src, i) * scale);
            var ints = Avx.ConvertToVector256Int32WithTruncation(rounded);
            var shorts = Sse2.PackSignedSaturate(ints.GetLower(), ints.GetUpper());
            var bytes = Sse2.PackSignedSaturate(shorts, shorts).AsByte() ^ Vector128.Create((byte)128);
            bytes.GetLower().StoreUnsafe(ref dst, i);
        }
        return 1 / multiplier;
    }

    private void ProjectPacked(ReadOnlySpan<float> input, Span<float> output, int rows, int[] correction, CancellationToken ct, int begin, int end)
    {
        if (rows < 0 || input.Length < (long)rows * width || output.Length < (long)rows * scales.Length ||
            begin < 0 || end > scales.Length || begin > end || ((begin | end) & 15) != 0)
            throw new ArgumentException("Invalid projection extent.");
        const int tile = 16;
        Span<byte> values = stackalloc byte[tile * width];
        Span<float> factors = stackalloc float[tile];
        int columns = scales.Length;
        int groups = width / 4;
        ref int source = ref MemoryMarshal.GetReference(MemoryMarshal.Cast<byte, int>(values));
        ref sbyte start = ref MemoryMarshal.GetReference(MemoryMarshal.Cast<byte, sbyte>(data.Span));
        for (int first = 0; first < rows; first += tile)
        {
            ct.ThrowIfCancellationRequested();
            int count = Math.Min(tile, rows - first);
            for (int r = 0; r < count; r++)
                factors[r] = Quantize(input.Slice((first + r) * width, width), values.Slice(r * width, width));
            for (int col = begin; col < end; col += 16)
            {
                ref sbyte panel = ref Unsafe.Add(ref start, col * width);
                var fix0 = Vector256.LoadUnsafe(ref correction[col]);
                var fix1 = Vector256.LoadUnsafe(ref correction[col + 8]);
                for (int r = 0; r < count; r += 4)
                {
                    ref int x = ref Unsafe.Add(ref source, r * groups);
                    var a0 = fix0; var a1 = fix1;
                    var b0 = fix0; var b1 = fix1;
                    var c0 = fix0; var c1 = fix1;
                    var d0 = fix0; var d1 = fix1;
                    int n = count - r;
                    if (n <= 2)
                    {
                        // Split even and odd groups for independent decode accumulators.
                        c0 = c1 = d0 = d1 = Vector256<int>.Zero;
                        for (int k = 0; k < groups; k += 2)
                        {
                            nuint offset = (nuint)k * 64;
                            var lo = Vector256.LoadUnsafe(ref panel, offset);
                            var hi = Vector256.LoadUnsafe(ref panel, offset + 32);
                            var nextLo = Vector256.LoadUnsafe(ref panel, offset + 64);
                            var nextHi = Vector256.LoadUnsafe(ref panel, offset + 96);
                            AccumulatePair(ref a0, ref a1, Unsafe.Add(ref x, k), lo, hi);
                            AccumulatePair(ref c0, ref c1, Unsafe.Add(ref x, k + 1), nextLo, nextHi);
                            if (n == 2)
                            {
                                AccumulatePair(ref b0, ref b1, Unsafe.Add(ref x, k + groups), lo, hi);
                                AccumulatePair(ref d0, ref d1, Unsafe.Add(ref x, k + groups + 1), nextLo, nextHi);
                            }
                        }
                        a0 += c0; a1 += c1;
                        b0 += d0; b1 += d1;
                    }
                    else
                    {
                        // A three-row tail reuses the third row for the unused fourth lane.
                        ref int last = ref Unsafe.Add(ref x, n == 3 ? 2 * groups : 3 * groups);
                        for (int k = 0; k < groups; k++)
                        {
                            nuint offset = (nuint)k * 64;
                            var lo = Vector256.LoadUnsafe(ref panel, offset);
                            var hi = Vector256.LoadUnsafe(ref panel, offset + 32);
                            AccumulatePair(ref a0, ref a1, Unsafe.Add(ref x, k), lo, hi);
                            AccumulatePair(ref b0, ref b1, Unsafe.Add(ref x, k + groups), lo, hi);
                            AccumulatePair(ref c0, ref c1, Unsafe.Add(ref x, k + 2 * groups), lo, hi);
                            AccumulatePair(ref d0, ref d1, Unsafe.Add(ref last, k), lo, hi);
                        }
                    }
                    int index = (first + r) * columns + col;
                    Store(output, index, col, a0, a1, factors[r]);
                    if (n > 1) Store(output, index + columns, col, b0, b1, factors[r + 1]);
                    if (n > 2) Store(output, index + 2 * columns, col, c0, c1, factors[r + 2]);
                    if (n > 3) Store(output, index + 3 * columns, col, d0, d1, factors[r + 3]);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulatePair(ref Vector256<int> a, ref Vector256<int> b, int word,
        Vector256<sbyte> lo, Vector256<sbyte> hi)
    {
        var x = Vector256.Create(word).AsByte();
        a = AvxVnni.MultiplyWideningAndAdd(a, x, lo);
        b = AvxVnni.MultiplyWideningAndAdd(b, x, hi);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void Store(Span<float> output, int index, int col, Vector256<int> lo, Vector256<int> hi, float factor)
    {
        var scale = Vector256.Create(factor);
        var a = Avx.ConvertToVector256Single(lo) * scale / Vector256.LoadUnsafe(ref scales[col]);
        var b = Avx.ConvertToVector256Single(hi) * scale / Vector256.LoadUnsafe(ref scales[col + 8]);
        (a + Vector256.LoadUnsafe(ref bias[col])).StoreUnsafe(ref output[index]);
        (b + Vector256.LoadUnsafe(ref bias[col + 8])).StoreUnsafe(ref output[index + 8]);
    }
}
#endif
