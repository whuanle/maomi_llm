using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32;

// Node 237, p2o.AveragePool.0. Kernel and stride are both 3x2, with no padding.
// The packed backbone ends here. The following 1x3 convolution expects CHW.
internal static class FinalPool
{
    private const int Channels = 480;
    private const int Width = 40;
    private const int Step = 2 * Channels;
    private const int Row = Width * Step;

    internal static void Run(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct)
    {
        if (x.Length != 3 * Row || y.Length != Channels * Width || x.Overlaps(y))
            throw new ArgumentException("Expected disjoint PP-OCRv4 final pool buffers.");
        if (!Avx2.IsSupported)
        {
            Scalar(x, y, ct);
            return;
        }

        ref float input = ref MemoryMarshal.GetReference(x);
        ref float output = ref MemoryMarshal.GetReference(y);
        // Both dimensions tile exactly. Each load covers four consecutive channels
        // of one pixel, and each store covers eight positions of one channel.
        for (int col = 0; col < Width; col += 8)
        for (int c = 0; c < Channels; c += 4)
        {
            if ((c & 63) == 0) ct.ThrowIfCancellationRequested();
            nuint i = (nuint)(col * Step + c);
            nuint o = (nuint)(c * Width + col);

            // Transpose two 4x4 tiles in parallel. Each 128-bit half holds four
            // channels, with columns 0..3 in the low half and 4..7 in the high half.
            var p0 = Vector256.Create(Pool4(ref input, i),            Pool4(ref input, i + 4 * Step));
            var p1 = Vector256.Create(Pool4(ref input, i + Step),     Pool4(ref input, i + 5 * Step));
            var p2 = Vector256.Create(Pool4(ref input, i + 2 * Step), Pool4(ref input, i + 6 * Step));
            var p3 = Vector256.Create(Pool4(ref input, i + 3 * Step), Pool4(ref input, i + 7 * Step));
            var lo01 = Avx.UnpackLow(p0, p1);
            var hi01 = Avx.UnpackHigh(p0, p1);
            var lo23 = Avx.UnpackLow(p2, p3);
            var hi23 = Avx.UnpackHigh(p2, p3);
            Avx.Shuffle(lo01, lo23, 0x44).StoreUnsafe(ref output, o);
            Avx.Shuffle(lo01, lo23, 0xee).StoreUnsafe(ref output, o + Width);
            Avx.Shuffle(hi01, hi23, 0x44).StoreUnsafe(ref output, o + 2 * Width);
            Avx.Shuffle(hi01, hi23, 0xee).StoreUnsafe(ref output, o + 3 * Width);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<float> Pool4(ref float x, nuint i)
    {
        // Match the original left-to-right FP64 additions and division exactly.
        var sum = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref x, i));
        sum += Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref x, i + Channels));
        sum += Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref x, i + Row));
        sum += Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref x, i + Row + Channels));
        sum += Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref x, i + 2 * Row));
        sum += Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref x, i + 2 * Row + Channels));
        return Avx.ConvertToVector128Single(sum / Vector256.Create(6.0));
    }

    private static void Scalar(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct)
    {
        for (int col = 0; col < Width; col++)
        {
            ct.ThrowIfCancellationRequested();
            for (int c = 0; c < Channels; c++)
            {
                int i = col * Step + c;
                double sum = (double)x[i] + x[i + Channels] + x[i + Row] + x[i + Row + Channels]
                    + x[i + 2 * Row] + x[i + 2 * Row + Channels];
                y[c * Width + col] = (float)(sum / 6);
            }
        }
    }
}
