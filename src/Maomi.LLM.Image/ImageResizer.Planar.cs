using System.Buffers;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Image;

public static partial class ImageResizer
{
    private readonly record struct PlanarSample(int Source, int Right, int Target, Vector512<byte> Mask,
        Vector512<double> Weight);

    private static int PlanarLanes => Avx512Vbmi.IsSupported ? 8 : 4;

    // Horizontal interpolation writes three contiguous planes into each cached row.
    // A VBMI shuffle reads 16 source pixels (up to 2:1 downscaling) or 32 (up to 4:1).
    // SSSE3 shuffles independent four-pixel left/right windows for upscaling only.
    private static PlanarSample[]? PreparePlanar(in ImageView source,
        ReadOnlySpan<BilinearSample> horizontal, CancellationToken cancellationToken)
    {
        int width = horizontal.Length;
        if (!UseAvx2Tensor || source.BytesPerPixel != 4 || source.Width < 16 ||
            width < 16 || source.Width > (Avx512Vbmi.IsSupported ? width * 4 : width))
            return null;

        int lanes = PlanarLanes;
        bool wide = source.Width > width * 2;
        int windowBytes = lanes == 4 ? 16 : wide ? 128 : 64;
        int rowBytes = source.Width * 4;
        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!ImageConverter.IsRowOpaque(source.Pixels.Slice(y * source.StrideBytes, rowBytes), 3))
                return null;
        }

        var samples = ArrayPool<PlanarSample>.Shared.Rent((width + lanes - 1) / lanes);
        Span<byte> mask = stackalloc byte[64];
        Span<double> weight = stackalloc double[8];
        mask.Clear();
        weight.Clear();
        for (int i = 0; i < width; i += lanes)
        {
            // Overlap the last block and slide its window left to keep every load in the row.
            int x = Math.Min(i, width - lanes);
            int offset = Math.Min(horizontal[x].Left, rowBytes - windowBytes);
            int right = lanes == 8 ? offset : Math.Min(horizontal[x].Right, rowBytes - 16);
            Debug.Assert(horizontal[x + lanes - 1].Left + 4 <= offset + windowBytes);
            Debug.Assert(horizontal[x + lanes - 1].Right + 4 <= right + windowBytes);
            for (int lane = 0; lane < lanes; lane++)
            {
                ref readonly var s = ref horizontal[x + lane];
                weight[lane] = s.Weight;
                for (int c = 0; c < 3; c++)
                {
                    // VBMI packs [left × 8, right × 8] for each channel. With SSSE3,
                    // each mask selects four values per channel from one endpoint.
                    int channel = c * (lanes == 8 ? 16 : 4);
                    mask[channel + lane] = (byte)(s.Left + c - offset);
                    mask[channel + (lanes == 8 ? 8 : 16) + lane] = (byte)(s.Right + c - right);
                }
            }
            samples[i / lanes] = new(offset, right, x, MemoryMarshal.Read<Vector512<byte>>(mask),
                Vector512.Create((ReadOnlySpan<double>)weight));
        }
        return samples;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void HorizontalPlanar(ReadOnlySpan<byte> input,
        ReadOnlySpan<PlanarSample> samples, int width, Span<double> destination)
    {
        fixed (byte* pixels = input)
        fixed (double* row = destination)
        {
            if (!Avx512Vbmi.IsSupported)
            {
                foreach (ref readonly var s in samples)
                {
                    var left = Ssse3.Shuffle(Sse2.LoadVector128(pixels + s.Source),
                        s.Mask.GetLower().GetLower());
                    var right = Ssse3.Shuffle(Sse2.LoadVector128(pixels + s.Right),
                        s.Mask.GetLower().GetUpper());
                    var output = row + s.Target;
                    var weight = s.Weight.GetLower();
                    Avx.Store(output, Blend4(left, right, weight));
                    Avx.Store(output + width, Blend4(Sse2.ShiftRightLogical128BitLane(left, 4),
                        Sse2.ShiftRightLogical128BitLane(right, 4), weight));
                    Avx.Store(output + 2 * width, Blend4(Sse2.ShiftRightLogical128BitLane(left, 8),
                        Sse2.ShiftRightLogical128BitLane(right, 8), weight));
                }
                return;
            }
            bool wide = input.Length / 4 > width * 2;
            foreach (ref readonly var s in samples)
            {
                var block = Avx512F.LoadVector512(pixels + s.Source);
                var packed = wide
                    ? Avx512Vbmi.PermuteVar64x8x2(block, s.Mask, Avx512F.LoadVector512(pixels + s.Source + 64))
                    : Avx512Vbmi.PermuteVar64x8(block, s.Mask);
                var output = row + s.Target;
                Avx512F.Store(output, Blend8(packed.GetLower().GetLower(), s.Weight));
                Avx512F.Store(output + width, Blend8(packed.GetLower().GetUpper(), s.Weight));
                Avx512F.Store(output + 2 * width, Blend8(packed.GetUpper().GetLower(), s.Weight));
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<double> Blend4(Vector128<byte> left, Vector128<byte> right,
        Vector256<double> weight)
    {
        var a = Avx.ConvertToVector256Double(Sse41.ConvertToVector128Int32(left));
        var b = Avx.ConvertToVector256Double(Sse41.ConvertToVector128Int32(right));
        return a + (b - a) * weight;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<double> Blend8(Vector128<byte> pixels, Vector512<double> weight)
    {
        var a = Avx512F.ConvertToVector512Double(Avx2.ConvertToVector256Int32(pixels));
        var b = Avx512F.ConvertToVector512Double(Avx2.ConvertToVector256Int32(
            Sse2.ShiftRightLogical128BitLane(pixels, 8)));
        return a + (b - a) * weight;
    }
}

