using System.Buffers;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Image;

/// <summary>Resizes packed pixel buffers without changing their pixel format.</summary>
public static class ImageResizer
{
    private static readonly bool UseAvx2Bilinear = Avx2.IsSupported;
    private static readonly bool UseAvx2Packed24Vertical = Avx2.IsSupported &&
        !IsAmdProcessor();

    /// <summary>Allocates and returns a tightly packed resized image.</summary>
    public static ImageBuffer Resize(in ImageView source, int width, int height,
        ImageResizeMode mode = ImageResizeMode.Bilinear,
        CancellationToken cancellationToken = default)
    {
        source.Validate();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        int stride = checked(width * source.BytesPerPixel);
        byte[] pixels = new byte[checked(height * stride)];
        Resize(in source, pixels, stride, width, height, mode, cancellationToken);
        return ImageBuffer.Create(pixels, width, height, source.Format);
    }

    /// <summary>Resizes into caller-owned storage and permits row padding.</summary>
    public static void Resize(in ImageView source, Span<byte> destination,
        int destinationStride, int width, int height,
        ImageResizeMode mode = ImageResizeMode.Bilinear,
        CancellationToken cancellationToken = default)
    {
        source.Validate();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        int rowBytes = checked(width * source.BytesPerPixel);
        if (destinationStride < rowBytes)
            throw new ArgumentOutOfRangeException(nameof(destinationStride));
        int required = ImageConverter.RequiredExtent(width, height, destinationStride,
            source.Format);
        if (destination.Length < required)
            throw new ArgumentException("Destination buffer is shorter than the image extent.",
                nameof(destination));
        if (source.Pixels.Overlaps(destination))
            throw new ArgumentException("Source and destination buffers must not overlap.",
                nameof(destination));
        if (mode is not (ImageResizeMode.Nearest or ImageResizeMode.Bilinear))
            throw new ArgumentOutOfRangeException(nameof(mode));
        cancellationToken.ThrowIfCancellationRequested();

        if (width == source.Width && height == source.Height)
        {
            for (int y = 0; y < height; y++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                source.Pixels.Slice(y * source.StrideBytes, rowBytes)
                    .CopyTo(destination.Slice(y * destinationStride, rowBytes));
            }
            return;
        }

        switch (mode)
        {
            case ImageResizeMode.Nearest:
                ResizeNearest(in source, destination, destinationStride, width, height,
                    cancellationToken);
                return;
            case ImageResizeMode.Bilinear:
                ResizeBilinear(in source, destination, destinationStride, width, height,
                    cancellationToken);
                return;
            default:
                throw new ArgumentOutOfRangeException(nameof(mode));
        }
    }

    private static void ResizeNearest(in ImageView source, Span<byte> destination,
        int destinationStride, int width, int height, CancellationToken cancellationToken)
    {
        int step = source.BytesPerPixel;
        int[] horizontal = ArrayPool<int>.Shared.Rent(width);
        try
        {
            for (int x = 0; x < width; x++)
                horizontal[x] = Math.Clamp((int)Math.Floor((x + 0.5d) * source.Width / width),
                    0, source.Width - 1) * step;
            for (int y = 0; y < height; y++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int sourceY = Math.Clamp((int)Math.Floor((y + 0.5d) * source.Height / height),
                    0, source.Height - 1);
                ReadOnlySpan<byte> inputRow = source.Pixels.Slice(sourceY * source.StrideBytes);
                Span<byte> outputRow = destination.Slice(y * destinationStride);
                for (int x = 0; x < width; x++)
                    inputRow.Slice(horizontal[x], step).CopyTo(outputRow.Slice(x * step, step));
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(horizontal);
        }
    }

    private static void ResizeBilinear(in ImageView source, Span<byte> destination,
        int destinationStride, int width, int height, CancellationToken cancellationToken)
    {
        int step = source.BytesPerPixel;
        double xScale = (double)source.Width / width;
        double yScale = (double)source.Height / height;
        BilinearSample[] horizontal = ArrayPool<BilinearSample>.Shared.Rent(width);
        try
        {
            for (int x = 0; x < width; x++)
            {
                double sourceX = Math.Clamp((x + 0.5d) * xScale - 0.5d, 0,
                    source.Width - 1);
                int x0 = (int)sourceX;
                int x1 = Math.Min(x0 + 1, source.Width - 1);
                double weight = sourceX - x0;
                horizontal[x] = new(x0 * step, x1 * step, weight, (float)weight);
            }

            if (step == 3)
            {
                double[] intermediate = ArrayPool<double>.Shared.Rent(checked(width * 6));
                try
                {
                    ResizeBilinearPacked24Cached(in source, destination, destinationStride, width,
                        height, horizontal, intermediate, cancellationToken);
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(intermediate);
                }
                return;
            }

            for (int y = 0; y < height; y++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                double sourceY = Math.Clamp((y + 0.5d) * yScale - 0.5d, 0,
                    source.Height - 1);
                int y0 = (int)sourceY;
                int y1 = Math.Min(y0 + 1, source.Height - 1);
                double yWeight = sourceY - y0;
                ReadOnlySpan<byte> top = source.Pixels.Slice(y0 * source.StrideBytes);
                ReadOnlySpan<byte> bottom = source.Pixels.Slice(y1 * source.StrideBytes);
                Span<byte> outputRow = destination.Slice(y * destinationStride);
                int x = 0;
                if (UseAvx2Bilinear && width >= 8)
                {
                    int vectorPixels = width / 8 * 8;
                    for (; x < vectorPixels; x += 8)
                    {
                        if (!TryInterpolateAvx2(top, bottom, horizontal, x, outputRow, step,
                            yWeight))
                        {
                            break;
                        }
                    }
                }
                for (; x < width; x++)
                {
                    BilinearSample sample = horizontal[x];
                    for (int channel = 0; channel < step; channel++)
                    {
                        double topValue = top[sample.Left + channel] +
                            (top[sample.Right + channel] - top[sample.Left + channel]) *
                            sample.Weight;
                        double bottomValue = bottom[sample.Left + channel] +
                            (bottom[sample.Right + channel] - bottom[sample.Left + channel]) *
                            sample.Weight;
                        double value = topValue + (bottomValue - topValue) * yWeight;
                        outputRow[x * step + channel] = (byte)Math.Clamp((int)(value + 0.5d),
                            0, 255);
                    }
                }
            }
        }
        finally
        {
            ArrayPool<BilinearSample>.Shared.Return(horizontal);
        }
    }

    private static unsafe bool TryInterpolateAvx2(ReadOnlySpan<byte> top,
        ReadOnlySpan<byte> bottom,
        ReadOnlySpan<BilinearSample> horizontal, int x, Span<byte> outputRow, int step,
        double yWeight)
    {
        int maximumRight = horizontal[x + 7].Right;
        if (step != 4 && maximumRight + 3 >= top.Length)
            return false;
        Vector256<int> leftOffsets = Vector256.Create(horizontal[x].Left,
            horizontal[x + 1].Left, horizontal[x + 2].Left, horizontal[x + 3].Left,
            horizontal[x + 4].Left, horizontal[x + 5].Left, horizontal[x + 6].Left,
            horizontal[x + 7].Left);
        Vector256<int> rightOffsets = Vector256.Create(horizontal[x].Right,
            horizontal[x + 1].Right, horizontal[x + 2].Right, horizontal[x + 3].Right,
            horizontal[x + 4].Right, horizontal[x + 5].Right, horizontal[x + 6].Right,
            horizontal[x + 7].Right);
        Vector256<float> verticalWeight = Vector256.Create((float)yWeight);
        Vector256<int> topLeftWords;
        Vector256<int> topRightWords;
        Vector256<int> bottomLeftWords;
        Vector256<int> bottomRightWords;
        fixed (byte* topPointer = top)
        fixed (byte* bottomPointer = bottom)
        {
            topLeftWords = Avx2.GatherVector256((int*)topPointer, leftOffsets, 1);
            topRightWords = Avx2.GatherVector256((int*)topPointer, rightOffsets, 1);
            bottomLeftWords = Avx2.GatherVector256((int*)bottomPointer, leftOffsets, 1);
            bottomRightWords = Avx2.GatherVector256((int*)bottomPointer, rightOffsets, 1);
        }

        for (int channel = 0; channel < step; channel++)
        {
            int shift = channel * 8;
            Vector256<float> topLeft = Vector256.ConvertToSingle(
                (topLeftWords >>> shift) & Vector256.Create(255));
            Vector256<float> topRight = Vector256.ConvertToSingle(
                (topRightWords >>> shift) & Vector256.Create(255));
            Vector256<float> bottomLeft = Vector256.ConvertToSingle(
                (bottomLeftWords >>> shift) & Vector256.Create(255));
            Vector256<float> bottomRight = Vector256.ConvertToSingle(
                (bottomRightWords >>> shift) & Vector256.Create(255));
            Vector256<float> horizontalWeights = Vector256.Create(
                horizontal[x].SingleWeight, horizontal[x + 1].SingleWeight,
                horizontal[x + 2].SingleWeight, horizontal[x + 3].SingleWeight,
                horizontal[x + 4].SingleWeight, horizontal[x + 5].SingleWeight,
                horizontal[x + 6].SingleWeight, horizontal[x + 7].SingleWeight);
            Vector256<float> topValues = topLeft + (topRight - topLeft) * horizontalWeights;
            Vector256<float> bottomValues = bottomLeft +
                (bottomRight - bottomLeft) * horizontalWeights;
            Vector256<float> values = topValues +
                (bottomValues - topValues) * verticalWeight;
            for (int lane = 0; lane < 8; lane++)
            {
                float value = values[lane];
                float fraction = value - MathF.Floor(value);
                outputRow[(x + lane) * step + channel] = MathF.Abs(fraction - 0.5f) < 0.001f
                    ? InterpolateScalar(top, bottom, horizontal[x + lane], channel, yWeight)
                    : (byte)Math.Clamp((int)(value + 0.5f), 0, 255);
            }
        }
        return true;
    }

    private static void ResizeBilinearPacked24Cached(in ImageView source, Span<byte> destination,
        int destinationStride, int width, int height,
        ReadOnlySpan<BilinearSample> horizontal, double[] intermediate,
        CancellationToken cancellationToken)
    {
        int rowValues = checked(width * 3);
        int firstRow = -1;
        int secondRow = -1;
        int firstOffset = 0;
        int secondOffset = rowValues;
        double yScale = (double)source.Height / height;
        for (int y = 0; y < height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            double sourceY = Math.Clamp((y + 0.5d) * yScale - 0.5d, 0,
                source.Height - 1);
            int topRow = (int)sourceY;
            int bottomRow = Math.Min(topRow + 1, source.Height - 1);
            double yWeight = sourceY - topRow;

            if (firstRow != topRow)
            {
                if (secondRow == topRow)
                {
                    (firstRow, secondRow) = (secondRow, firstRow);
                    (firstOffset, secondOffset) = (secondOffset, firstOffset);
                }
                else
                {
                    ResizeHorizontalPacked24Row(in source, topRow, horizontal, width,
                        intermediate.AsSpan(firstOffset, rowValues));
                    firstRow = topRow;
                }
            }
            if (secondRow != bottomRow)
            {
                if (firstRow == bottomRow)
                {
                    secondRow = firstRow;
                    secondOffset = firstOffset;
                }
                else
                {
                    ResizeHorizontalPacked24Row(in source, bottomRow, horizontal, width,
                        intermediate.AsSpan(secondOffset, rowValues));
                    secondRow = bottomRow;
                }
            }

            ReadOnlySpan<double> top = intermediate.AsSpan(firstOffset, rowValues);
            ReadOnlySpan<double> bottom = intermediate.AsSpan(secondOffset, rowValues);
            Span<byte> output = destination.Slice(y * destinationStride, width * 3);
            if (UseAvx2Packed24Vertical && rowValues >= 8)
            {
                InterpolatePacked24VerticalAvx2(top, bottom, output, yWeight);
                continue;
            }
            InterpolatePacked24VerticalScalar(top, bottom, output, yWeight);
        }
    }

    private static unsafe void InterpolatePacked24VerticalAvx2(ReadOnlySpan<double> top,
        ReadOnlySpan<double> bottom, Span<byte> output, double yWeight)
    {
        int vectorValues = output.Length / 8 * 8;
        Vector256<double> verticalWeight = Vector256.Create(yWeight);
        Vector256<double> rounding = Vector256.Create(0.5d);
        fixed (double* topPointer = top)
        fixed (double* bottomPointer = bottom)
        fixed (byte* outputPointer = output)
        {
            for (int value = 0; value < vectorValues; value += 8)
            {
                Vector256<double> low = Avx.LoadVector256(topPointer + value) +
                    (Avx.LoadVector256(bottomPointer + value) -
                        Avx.LoadVector256(topPointer + value)) * verticalWeight;
                Vector256<double> high = Avx.LoadVector256(topPointer + value + 4) +
                    (Avx.LoadVector256(bottomPointer + value + 4) -
                        Avx.LoadVector256(topPointer + value + 4)) * verticalWeight;
                Vector128<int> lowIntegers = Avx.ConvertToVector128Int32WithTruncation(
                    low + rounding);
                Vector128<int> highIntegers = Avx.ConvertToVector128Int32WithTruncation(
                    high + rounding);
                Vector128<short> words = Sse2.PackSignedSaturate(lowIntegers, highIntegers);
                Vector128<byte> bytes = Sse2.PackUnsignedSaturate(words, Vector128<short>.Zero);
                *(ulong*)(outputPointer + value) = bytes.AsUInt64().ToScalar();
            }
        }
        InterpolatePacked24VerticalScalar(top[vectorValues..], bottom[vectorValues..],
            output[vectorValues..], yWeight);
    }

    private static void InterpolatePacked24VerticalScalar(ReadOnlySpan<double> top,
        ReadOnlySpan<double> bottom, Span<byte> output, double yWeight)
    {
        for (int value = 0; value < output.Length; value++)
        {
            double interpolated = top[value] + (bottom[value] - top[value]) * yWeight;
            output[value] = (byte)Math.Clamp((int)(interpolated + 0.5d), 0, 255);
        }
    }

    private static void ResizeHorizontalPacked24Row(in ImageView source, int row,
        ReadOnlySpan<BilinearSample> horizontal, int width, Span<double> destination)
    {
        ReadOnlySpan<byte> input = source.Pixels.Slice(row * source.StrideBytes);
        for (int x = 0; x < width; x++)
        {
            BilinearSample sample = horizontal[x];
            int output = x * 3;
            for (int channel = 0; channel < 3; channel++)
            {
                destination[output + channel] = input[sample.Left + channel] +
                    (input[sample.Right + channel] - input[sample.Left + channel]) *
                    sample.Weight;
            }
        }
    }

    private static byte InterpolateScalar(ReadOnlySpan<byte> top, ReadOnlySpan<byte> bottom,
        in BilinearSample sample, int channel, double yWeight)
    {
        double topValue = top[sample.Left + channel] +
            (top[sample.Right + channel] - top[sample.Left + channel]) * sample.Weight;
        double bottomValue = bottom[sample.Left + channel] +
            (bottom[sample.Right + channel] - bottom[sample.Left + channel]) * sample.Weight;
        double value = topValue + (bottomValue - topValue) * yWeight;
        return (byte)Math.Clamp((int)(value + 0.5d), 0, 255);
    }

    private static bool IsAmdProcessor()
    {
        (_, int ebx, int ecx, int edx) = X86Base.CpuId(0, 0);
        return ebx == 0x68747541 && edx == 0x69746E65 && ecx == 0x444D4163;
    }

    private readonly record struct BilinearSample(int Left, int Right, double Weight,
        float SingleWeight);
}
