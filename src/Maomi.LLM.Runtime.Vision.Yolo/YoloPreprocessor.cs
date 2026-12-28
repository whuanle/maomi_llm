using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal readonly record struct YoloLetterbox(
    int ModelWidth,
    int ModelHeight,
    double Scale,
    int PadLeft,
    int PadTop,
    int SourceWidth,
    int SourceHeight);

internal interface IYoloPreprocessCheckpoint
{
    void Row(int row);
}

internal sealed class YoloPreprocessor
{
    internal const float NormalizedPadding = 114f / 255f;
    private const int MaximumModelSize = 640;
    private const double InverseByteMaximum = 1d / 255d;
    private const int InterpolationScale = 1 << 11;
    private readonly record struct HorizontalSample(
        int LeftOffset,
        int RightOffset,
        int LeftWeight,
        int RightWeight);
    private readonly IYoloPreprocessCheckpoint? _checkpoint;

    internal YoloPreprocessor(IYoloPreprocessCheckpoint? checkpoint = null) => _checkpoint = checkpoint;

    public YoloLetterbox Prepare(in YoloImage image, int modelSize, Span<float> input,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        image.Validate();
        if (modelSize is <= 0 or > MaximumModelSize)
            throw new ArgumentOutOfRangeException(nameof(modelSize), $"Model size must be 1..{MaximumModelSize}.");
        int plane = modelSize * modelSize;
        int expectedLength = 3 * plane;
        if (input.Length != expectedLength)
            throw new ArgumentException($"Model input length must be exactly {expectedLength}.", nameof(input));
        if (image.Pixels.Overlaps(MemoryMarshal.AsBytes(input)))
            throw new ArgumentException("The pixel and model input buffers must not overlap.", nameof(input));

        var letterbox = GetLetterbox(image.Width, image.Height, modelSize,
            out int resizedWidth, out int resizedHeight);
        int padLeft = letterbox.PadLeft;
        int padTop = letterbox.PadTop;

        int blocks = Avx2.IsSupported && image.Width >= 6 ? resizedWidth / 8 : 0;
        int ratio = image.Width / resizedWidth;
        bool integerRatio = ratio > 0 && ratio * resizedWidth == image.Width &&
            ratio * resizedHeight == image.Height;
        Span<HorizontalSample> horizontalSamples = stackalloc HorizontalSample[resizedWidth];
        int firstSample = integerRatio ? blocks * 8 : 0;
        for (int column = firstSample; column < resizedWidth; column++)
        {
            BilinearCoefficients(column, image.Width, resizedWidth, clamp: true, out int x0,
                out int leftWeight, out int rightWeight);
            int x1 = Math.Min(x0 + 1, image.Width - 1);
            horizontalSamples[column] = new(x0 * 3, x1 * 3, leftWeight, rightWeight);
        }

        // The content is overwritten exactly once, including the scalar tail. Fill only
        // the padding so a reused tensor cannot retain values from a previous aspect ratio.
        int contentEnd = (padTop + resizedHeight) * modelSize;
        for (int channel = 0; channel < 3; channel++)
        {
            var values = input.Slice(channel * plane, plane);
            values[..(padTop * modelSize)].Fill(NormalizedPadding);
            values[contentEnd..].Fill(NormalizedPadding);
        }

        Span<HorizontalBlock> plan = stackalloc HorizontalBlock[integerRatio ? 0 : blocks];
        if (!plan.IsEmpty)
            BuildPlan(horizontalSamples, image.Width, plan);
        Span<Vector128<short>> first = stackalloc Vector128<short>[plan.Length * 3];
        Span<Vector128<short>> second = stackalloc Vector128<short>[plan.Length * 3];
        int firstRow = -1;
        int secondRow = -1;
        for (int row = 0; row < resizedHeight; row++)
        {
            _checkpoint?.Row(row);
            cancellationToken.ThrowIfCancellationRequested();
            BilinearCoefficients(row, image.Height, resizedHeight, clamp: false, out int sourceY,
                out int topWeight, out int bottomWeight);
            int y0 = Math.Clamp(sourceY, 0, image.Height - 1);
            int y1 = Math.Clamp(sourceY + 1, 0, image.Height - 1);
            ReadOnlySpan<byte> top = image.Pixels[(y0 * image.StrideBytes)..];
            ReadOnlySpan<byte> bottom = image.Pixels[(y1 * image.StrideBytes)..];
            int destinationRow = (row + padTop) * modelSize;

            if (resizedWidth < modelSize)
            {
                for (int channel = 0; channel < 3; channel++)
                {
                    var values = input.Slice(channel * plane + destinationRow, modelSize);
                    values[..padLeft].Fill(NormalizedPadding);
                    values[(padLeft + resizedWidth)..].Fill(NormalizedPadding);
                }
            }

            if (blocks > 0)
            {
                int offset = destinationRow + padLeft;
                if (integerRatio && ratio == 1)
                    WriteRgb(top, input, offset, plane, blocks);
                else if (integerRatio)
                    WriteReduction(top, bottom, input, offset, plane, blocks, ratio);
                else
                {
                    if (firstRow != y0)
                    {
                        if (secondRow == y0)
                        {
                            var previous = first;
                            first = second;
                            second = previous;
                            (firstRow, secondRow) = (secondRow, firstRow);
                        }
                        else
                        {
                            FilterRow(top, plan, first, resizedWidth < image.Width);
                            firstRow = y0;
                        }
                    }
                    if (secondRow != y1 && y1 != y0)
                    {
                        FilterRow(bottom, plan, second, resizedWidth < image.Width);
                        secondRow = y1;
                    }
                    WriteFiltered(first, y0 == y1 ? first : second, topWeight, bottomWeight,
                        input, offset, plane);
                }
            }

            for (int column = blocks * 8; column < resizedWidth; column++)
            {
                ref readonly HorizontalSample horizontal = ref horizontalSamples[column];
                int destination = destinationRow + padLeft + column;

                byte red = Interpolate(top, bottom, in horizontal, topWeight, bottomWeight, 0);
                byte green = Interpolate(top, bottom, in horizontal, topWeight, bottomWeight, 1);
                byte blue = Interpolate(top, bottom, in horizontal, topWeight, bottomWeight, 2);

                input[destination] = (float)(red * InverseByteMaximum);
                input[plane + destination] = (float)(green * InverseByteMaximum);
                input[2 * plane + destination] = (float)(blue * InverseByteMaximum);
            }
        }

        cancellationToken.ThrowIfCancellationRequested();
        return letterbox;
    }

    private readonly record struct HorizontalBlock(Vector256<short> Weights,
        Vector256<int> Offsets, Vector128<byte> LowMask, Vector128<byte> HighMask);

    private static void BuildPlan(ReadOnlySpan<HorizontalSample> columns, int width,
        Span<HorizontalBlock> blocks)
    {
        Span<short> weights = stackalloc short[16];
        Span<int> offsets = stackalloc int[8];
        Span<byte> mask = stackalloc byte[16];
        for (int i = 0; i < blocks.Length; i++)
        {
            var group = columns.Slice(i * 8, 8);
            for (int j = 0; j < 8; j++)
            {
                ref readonly var column = ref group[j];
                offsets[j] = column.LeftOffset;
                weights[j * 2] = (short)column.LeftWeight;
                weights[j * 2 + 1] = (short)column.RightWeight;
            }
            if (columns.Length >= width)
            {
                // Four consecutive output columns need at most five RGB pixels when
                // enlarging. Slide the two 16-byte windows left at the right edge.
                offsets[0] = Math.Min(offsets[0], width * 3 - 16);
                offsets[4] = Math.Min(offsets[4], width * 3 - 16);
                for (int j = 0; j < 8; j++)
                {
                    int start = offsets[j & 4];
                    mask[j * 2] = (byte)(group[j].LeftOffset - start);
                    mask[j * 2 + 1] = (byte)(group[j].RightOffset - start);
                }
            }
            else
                mask.Clear();
            var indices = MemoryMarshal.Read<Vector128<byte>>(mask);
            blocks[i] = new(MemoryMarshal.Read<Vector256<short>>(MemoryMarshal.AsBytes(weights)),
                MemoryMarshal.Read<Vector256<int>>(MemoryMarshal.AsBytes(offsets)), indices,
                Sse2.ShiftRightLogical128BitLane(indices, 8));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void FilterRow(ReadOnlySpan<byte> pixels, ReadOnlySpan<HorizontalBlock> plan,
        Span<Vector128<short>> output, bool downscale)
    {
        fixed (byte* row = pixels)
        {
            for (int i = 0; i < plan.Length; i++)
            {
                ref readonly var block = ref plan[i];
                if (downscale)
                {
                    // For a strict reduction each left endpoint precedes the final pixel.
                    // The overlapping 4-byte reads stay inside the six-byte RGB pair.
                    var a = Avx2.GatherVector256((int*)row, block.Offsets, 1);
                    var b = Avx2.GatherVector256((int*)(row + 2), block.Offsets, 1) >>> 8;
                    var pairs = Vector256.Create(0x00ff00ff);
                    output[3 * i] = BlendPairs(((a & Vector256.Create(255)) | (b << 16)) & pairs, block.Weights);
                    output[3 * i + 1] = BlendPairs((((a >>> 8) & Vector256.Create(255)) | ((b >>> 8) << 16)) & pairs, block.Weights);
                    output[3 * i + 2] = BlendPairs(((a >>> 16) & Vector256.Create(255)) | (b & Vector256.Create(0xff0000)), block.Weights);
                }
                else
                {
                    var a = Sse2.LoadVector128(row + block.Offsets.GetElement(0));
                    var b = Sse2.LoadVector128(row + block.Offsets.GetElement(4));
                    output[3 * i] = BlendWindows(a, b, in block, 0);
                    output[3 * i + 1] = BlendWindows(a, b, in block, 1);
                    output[3 * i + 2] = BlendWindows(a, b, in block, 2);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<short> BlendWindows(Vector128<byte> a, Vector128<byte> b,
        in HorizontalBlock block, byte channel)
    {
        var delta = Vector128.Create(channel);
        var low = Ssse3.Shuffle(a, block.LowMask + delta);
        var high = Ssse3.Shuffle(b, block.HighMask + delta);
        var bytes = Sse2.UnpackLow(low.AsUInt64(), high.AsUInt64()).AsByte();
        return BlendPairs(Avx2.ConvertToVector256Int16(bytes).AsInt32(), block.Weights);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector128<short> BlendPairs(Vector256<int> pairs, Vector256<short> weights)
    {
        // The scalar kernel first discards four bits. 255 * 2048 >> 4 = 32640,
        // so signed packing and the subsequent high-word products are exact.
        var values = Avx2.MultiplyAddAdjacent(pairs.AsInt16(), weights) >> 4;
        return Sse2.PackSignedSaturate(values.GetLower(), values.GetUpper());
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void WriteFiltered(ReadOnlySpan<Vector128<short>> first,
        ReadOnlySpan<Vector128<short>> second, int topWeight, int bottomWeight,
        Span<float> input, int offset, int plane)
    {
        var a = Vector128.Create((short)topWeight);
        var b = Vector128.Create((short)bottomWeight);
        for (int channel = 0; channel < 3; channel++)
        {
            int index = offset + channel * plane;
            for (int i = channel; i < first.Length; i += 3, index += 8)
            {
                var sum = Sse2.MultiplyHigh(first[i], a) + Sse2.MultiplyHigh(second[i], b);
                var rounded = (sum + Vector128.Create((short)2)) >> 2;
                var values = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(rounded));
                Normalize(values).CopyTo(input[index..]);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Normalize(Vector256<float> values)
    {
        // x/255 = x/256 + x/(256*255). The first term is exact. Fusing
        // the correction matches double normalization for all 256 byte values.
        if (Fma.IsSupported)
            return Fma.MultiplyAdd(values, Vector256.Create(1f / (256 * 255)),
                values * Vector256.Create(1f / 256));
        return values / Vector256.Create(255f);
    }

    // In the 11-bit reference formula integer ratios have either a single nonzero
    // weight (2048) or two equal weights (1024). The latter reduces exactly to
    // (a + b + c + d + 2) >> 2. This shortcut also avoids the horizontal row cache.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void WriteReduction(ReadOnlySpan<byte> first, ReadOnlySpan<byte> second,
        Span<float> input, int offset, int plane, int blocks, int ratio)
    {
        var offsets = Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7) * Vector256.Create(3 * ratio);
        var mask = Vector256.Create(255);
        fixed (byte* row0 = first)
        fixed (byte* row1 = second)
        {
            for (int i = 0; i < blocks; i++)
            {
                int source = 3 * (i * 8 * ratio + (ratio - 1) / 2);
                var a = Avx2.GatherVector256((int*)(row0 + source), offsets, 1);
                int destination = offset + i * 8;
                if ((ratio & 1) == 0)
                {
                    // Use the last four bytes of the six-byte pair for right-side reads.
                    var b = Avx2.GatherVector256((int*)(row0 + source + 2), offsets, 1) >>> 8;
                    var c = Avx2.GatherVector256((int*)(row1 + source), offsets, 1);
                    var d = Avx2.GatherVector256((int*)(row1 + source + 2), offsets, 1) >>> 8;
                    for (int channel = 0; channel < 3; channel++)
                    {
                        var sum = (a & mask) + (b & mask) + (c & mask) + (d & mask);
                        var values = Avx.ConvertToVector256Single((sum + Vector256.Create(2)) >>> 2);
                        Normalize(values).CopyTo(input[destination..]);
                        destination += plane;
                        a >>>= 8;
                        b >>>= 8;
                        c >>>= 8;
                        d >>>= 8;
                    }
                }
                else
                {
                    for (int channel = 0; channel < 3; channel++)
                    {
                        var values = Avx.ConvertToVector256Single(a & mask);
                        Normalize(values).CopyTo(input[destination..]);
                        destination += plane;
                        a >>>= 8;
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void WriteRgb(ReadOnlySpan<byte> source, Span<float> input,
        int offset, int plane, int blocks)
    {
        for (int block = 0; block < blocks; block++)
        {
            var pixels = source[(block * 24)..];
            var a = MemoryMarshal.Read<Vector128<byte>>(pixels);
            var b = MemoryMarshal.Read<Vector128<byte>>(pixels[8..]);
            for (int c = 0; c < 3; c++)
            {
                var mask = Vector128.Create(0x09060300u).AsByte() + Vector128.Create((byte)c);
                var low = Ssse3.Shuffle(a, mask);
                var high = Ssse3.Shuffle(b, mask + Vector128.Create((byte)4));
                var packed = Sse2.UnpackLow(low.AsUInt32(), high.AsUInt32()).AsByte();
                var values = Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(packed));
                Normalize(values).CopyTo(input[(offset + c * plane + 8 * block)..]);
            }
        }
    }

    internal static YoloLetterbox GetLetterbox(int width, int height, int modelSize,
        out int resizedWidth, out int resizedHeight)
    {
        double scale = modelSize / (double)Math.Max(width, height);
        resizedWidth = RoundResizedExtent(width * scale);
        resizedHeight = RoundResizedExtent(height * scale);
        return new(modelSize, modelSize, scale,
            RoundPadding((modelSize - resizedWidth) * 0.5d),
            RoundPadding((modelSize - resizedHeight) * 0.5d), width, height);
    }

    public YoloBox Restore(YoloBox box, in YoloLetterbox letterbox)
    {
        double inverseScale = 1d / letterbox.Scale;
        double x1 = (box.X - letterbox.PadLeft) * inverseScale;
        double y1 = (box.Y - letterbox.PadTop) * inverseScale;
        double x2 = (box.X + (double)box.Width - letterbox.PadLeft) * inverseScale;
        double y2 = (box.Y + (double)box.Height - letterbox.PadTop) * inverseScale;
        x1 = Math.Clamp(x1, 0d, letterbox.SourceWidth);
        y1 = Math.Clamp(y1, 0d, letterbox.SourceHeight);
        x2 = Math.Clamp(x2, 0d, letterbox.SourceWidth);
        y2 = Math.Clamp(y2, 0d, letterbox.SourceHeight);
        return box with
        {
            X = (float)x1,
            Y = (float)y1,
            Width = (float)(x2 - x1),
            Height = (float)(y2 - y1),
        };
    }

    private static int RoundResizedExtent(double idealExtent) =>
        Math.Max(1, (int)Math.Round(idealExtent, MidpointRounding.ToEven));

    private static int RoundPadding(double paddingHalf) =>
        (int)Math.Round(paddingHalf - 0.1d, MidpointRounding.ToEven);

    private static void BilinearCoefficients(int destination, int source, int target, bool clamp,
        out int sourceIndex, out int firstWeight, out int secondWeight)
    {
        float coordinate = (float)((destination + 0.5d) * (source / (double)target) - 0.5d);
        sourceIndex = (int)MathF.Floor(coordinate);
        float fraction = coordinate - sourceIndex;
        if (clamp && sourceIndex < 0)
        {
            sourceIndex = 0;
            fraction = 0;
        }
        else if (clamp && sourceIndex >= source - 1)
        {
            sourceIndex = source - 1;
            fraction = 0;
        }
        firstWeight = (int)MathF.Round((1f - fraction) * InterpolationScale,
            MidpointRounding.ToEven);
        secondWeight = (int)MathF.Round(fraction * InterpolationScale,
            MidpointRounding.ToEven);
    }

    private static byte Interpolate(ReadOnlySpan<byte> top, ReadOnlySpan<byte> bottom,
        in HorizontalSample horizontal, int topWeight, int bottomWeight, int channel)
    {
        int topHorizontal = top[horizontal.LeftOffset + channel] * horizontal.LeftWeight +
            top[horizontal.RightOffset + channel] * horizontal.RightWeight;
        int bottomHorizontal = bottom[horizontal.LeftOffset + channel] * horizontal.LeftWeight +
            bottom[horizontal.RightOffset + channel] * horizontal.RightWeight;
        return (byte)((((topWeight * (topHorizontal >> 4)) >> 16) +
            ((bottomWeight * (bottomHorizontal >> 4)) >> 16) + 2) >> 2);
    }
}
