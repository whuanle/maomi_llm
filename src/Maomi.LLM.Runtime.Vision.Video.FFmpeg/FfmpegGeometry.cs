using Maomi.LLM.Runtime.Models.Vision.Video;

namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

internal readonly record struct FfmpegEncodedGeometry(
    int Width,
    int Height,
    int SampleAspectRatioNumerator,
    int SampleAspectRatioDenominator,
    int RotationDegrees = 0);

internal sealed record FfmpegGeometryPlan(
    YoloVideoGeometry Geometry,
    int UnrotatedWidth,
    int UnrotatedHeight);

internal static class FfmpegGeometry
{
    internal static FfmpegGeometryPlan Create(
        FfmpegEncodedGeometry encoded,
        FfmpegVideoOptions options)
    {
        try
        {
            options.Validate();
        }
        catch (ArgumentException)
        {
            throw new FfmpegVideoException(
                0, YoloVideoSourceError.InvalidArgument, false);
        }

        if (encoded.Width is <= 0 or > 4096 ||
            encoded.Height is <= 0 or > 4096 ||
            encoded.SampleAspectRatioNumerator <= 0 ||
            encoded.SampleAspectRatioDenominator <= 0 ||
            encoded.RotationDegrees is not (0 or 90 or 180 or 270))
        {
            throw new FfmpegVideoException(0, YoloVideoSourceError.Unsupported, false);
        }

        int uncorrectedWidth;
        int displayWidth;
        int displayHeight;
        try
        {
            long numerator = checked(
                (long)encoded.Width * encoded.SampleAspectRatioNumerator);
            uncorrectedWidth = checked((int)RoundRatio(
                numerator, encoded.SampleAspectRatioDenominator));
            if (encoded.RotationDegrees is 90 or 270)
            {
                displayWidth = encoded.Height;
                displayHeight = uncorrectedWidth;
            }
            else
            {
                displayWidth = uncorrectedWidth;
                displayHeight = encoded.Height;
            }
        }
        catch (OverflowException)
        {
            throw new FfmpegVideoException(0, YoloVideoSourceError.Unsupported, false);
        }

        if (displayWidth is <= 0 or > 4096 || displayHeight is <= 0 or > 4096)
            throw new FfmpegVideoException(0, YoloVideoSourceError.Unsupported, false);

        double widthScale = Math.Min(1D, (double)options.MaximumWidth / displayWidth);
        double heightScale = Math.Min(1D, (double)options.MaximumHeight / displayHeight);
        double scale = Math.Min(widthScale, heightScale);
        int decodedWidth = Math.Max(1, checked((int)Math.Round(
            displayWidth * scale, MidpointRounding.ToEven)));
        int decodedHeight = Math.Max(1, checked((int)Math.Round(
            displayHeight * scale, MidpointRounding.ToEven)));
        int strideBytes = checked(decodedWidth * 3);
        long pixelExtent = checked((long)decodedHeight * strideBytes);
        if (pixelExtent > options.MaximumFrameBytes)
            throw new FfmpegVideoException(0, YoloVideoSourceError.LimitExceeded, false);

        int unrotatedWidth = encoded.RotationDegrees is 90 or 270
            ? decodedHeight
            : decodedWidth;
        int unrotatedHeight = encoded.RotationDegrees is 90 or 270
            ? decodedWidth
            : decodedHeight;
        var geometry = new YoloVideoGeometry(
            encoded.Width,
            encoded.Height,
            displayWidth,
            displayHeight,
            decodedWidth,
            decodedHeight,
            strideBytes,
            encoded.RotationDegrees,
            encoded.SampleAspectRatioNumerator,
            encoded.SampleAspectRatioDenominator);
        return new FfmpegGeometryPlan(geometry, unrotatedWidth, unrotatedHeight);
    }

    private static long RoundRatio(long numerator, int denominator)
    {
        long quotient = numerator / denominator;
        long remainder = numerator % denominator;
        long doubled = checked(remainder * 2);
        if (doubled > denominator || (doubled == denominator && (quotient & 1) != 0))
            quotient++;
        return quotient;
    }
}
