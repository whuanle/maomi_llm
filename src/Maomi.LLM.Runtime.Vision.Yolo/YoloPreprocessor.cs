using System.Runtime.InteropServices;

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

        Span<HorizontalSample> horizontalSamples = stackalloc HorizontalSample[resizedWidth];
        for (int column = 0; column < resizedWidth; column++)
        {
            BilinearCoefficients(column, image.Width, resizedWidth, clamp: true, out int x0,
                out int leftWeight, out int rightWeight);
            int x1 = Math.Min(x0 + 1, image.Width - 1);
            horizontalSamples[column] = new(x0 * 3, x1 * 3, leftWeight, rightWeight);
        }

        input.Fill(NormalizedPadding);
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

            for (int column = 0; column < resizedWidth; column++)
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
