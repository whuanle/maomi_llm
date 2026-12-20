using Maomi.LLM.Runtime.Models.Vision.Video;

namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

internal sealed record FfmpegPtsResult(
    long RawValue,
    long EpochValue,
    int TimeBaseNumerator,
    int TimeBaseDenominator);

internal sealed class FfmpegPts
{
    internal const long NoTimestamp = long.MinValue;
    internal const long AlternateNoTimestamp = long.MinValue + 1;
    private bool _initialized;
    private long _origin;
    private long _previousRaw;
    private long _previousEpoch;
    private int _timeBaseNumerator;
    private int _timeBaseDenominator;

    internal FfmpegPtsResult? Convert(long rawValue, int numerator, int denominator)
    {
        if (IsNoTimestamp(rawValue))
            return null;
        if (numerator <= 0 || denominator <= 0)
            throw FormatError();

        if (!_initialized)
        {
            _initialized = true;
            _origin = rawValue;
            _previousRaw = rawValue;
            _previousEpoch = 0;
            _timeBaseNumerator = numerator;
            _timeBaseDenominator = denominator;
            return new FfmpegPtsResult(rawValue, 0, numerator, denominator);
        }

        if (_timeBaseNumerator != numerator || _timeBaseDenominator != denominator)
            throw FormatError();

        long unwrapped;
        long epoch;
        try
        {
            unwrapped = Unwrap(rawValue, _previousRaw);
            epoch = checked(unwrapped - _origin);
        }
        catch (OverflowException)
        {
            throw FormatError();
        }

        if (epoch < 0 || epoch < _previousEpoch)
            throw FormatError();
        _previousRaw = unwrapped;
        _previousEpoch = epoch;
        return new FfmpegPtsResult(rawValue, epoch, numerator, denominator);
    }

    internal static long Unwrap(long value, long previous)
    {
        if (IsNoTimestamp(value) || IsNoTimestamp(previous))
            throw FormatError();
        return checked(previous + unchecked(value - previous));
    }

    internal static bool IsNoTimestamp(long value) =>
        value is NoTimestamp or AlternateNoTimestamp;

    private static FfmpegVideoException FormatError() =>
        new(0, YoloVideoSourceError.FormatError, false);
}
