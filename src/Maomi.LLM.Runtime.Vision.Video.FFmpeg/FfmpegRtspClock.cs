using Maomi.LLM.Runtime.Models.Vision.Video;

namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

internal sealed class FfmpegRtspClock
{
    private bool _initialized;
    private bool _synthetic;
    private uint _previousRaw;
    private long _epoch;
    private long _syntheticFrame;
    private int _numerator;
    private int _denominator;

    internal FfmpegPtsResult? ConvertOrSynthesize(
        long rawValue,
        int numerator,
        int denominator,
        int frameRateNumerator,
        int frameRateDenominator)
    {
        if (_synthetic || FfmpegPts.IsNoTimestamp(rawValue))
            return Synthesize(
                numerator, denominator, frameRateNumerator, frameRateDenominator);
        return Convert(rawValue, numerator, denominator);
    }

    internal FfmpegPtsResult? Convert(long rawValue, int numerator, int denominator)
    {
        if (FfmpegPts.IsNoTimestamp(rawValue))
            return null;
        if (numerator <= 0 || denominator <= 0 ||
            rawValue < 0 || rawValue > uint.MaxValue)
            throw FormatError();

        uint raw = unchecked((uint)rawValue);
        if (!_initialized)
        {
            _initialized = true;
            _previousRaw = raw;
            _numerator = numerator;
            _denominator = denominator;
            return new FfmpegPtsResult(rawValue, 0, numerator, denominator);
        }

        if (_numerator != numerator || _denominator != denominator)
            throw FormatError();
        uint modularDelta = unchecked(raw - _previousRaw);
        if (modularDelta > int.MaxValue)
            throw FormatError();
        try
        {
            _epoch = checked(_epoch + modularDelta);
        }
        catch (OverflowException)
        {
            throw FormatError();
        }
        _previousRaw = raw;
        return new FfmpegPtsResult(raw, _epoch, numerator, denominator);
    }

    private FfmpegPtsResult? Synthesize(
        int numerator,
        int denominator,
        int frameRateNumerator,
        int frameRateDenominator)
    {
        if (numerator <= 0 || denominator <= 0 ||
            frameRateNumerator <= 0 || frameRateDenominator <= 0)
        {
            return null;
        }

        if (!_initialized)
        {
            _initialized = true;
            _synthetic = true;
            _numerator = numerator;
            _denominator = denominator;
            return new FfmpegPtsResult(0, 0, numerator, denominator);
        }

        if (!_synthetic || _numerator != numerator || _denominator != denominator)
            throw FormatError();
        try
        {
            _syntheticFrame = checked(_syntheticFrame + 1);
            long tickNumerator = checked(
                (long)denominator * frameRateDenominator);
            long tickDenominator = checked(
                (long)numerator * frameRateNumerator);
            long timestamp = checked(checked(_syntheticFrame * tickNumerator) /
                tickDenominator);
            return new FfmpegPtsResult(timestamp, timestamp, numerator, denominator);
        }
        catch (OverflowException)
        {
            throw FormatError();
        }
    }

    private static FfmpegVideoException FormatError() =>
        new(0, YoloVideoSourceError.FormatError, false);
}
