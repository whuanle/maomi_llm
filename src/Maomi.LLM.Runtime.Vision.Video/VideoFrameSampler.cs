using System.Diagnostics;
using System.Globalization;
using System.Numerics;

namespace Maomi.LLM.Runtime.Models.Vision.Video;

internal sealed class VideoFrameSampler
{
    private readonly long _intervalNumerator;
    private readonly long _intervalDenominator;
    private SamplingClock _clock;
    private long _originPosition;
    private long _lastPosition;
    private int _timeBaseNumerator;
    private int _timeBaseDenominator;
    private long _nextSlot = 1;

    private VideoFrameSampler(
        long intervalNumerator,
        long intervalDenominator)
    {
        _intervalNumerator = intervalNumerator;
        _intervalDenominator = intervalDenominator;
    }

    internal bool IsEnabled => _intervalDenominator != 0;

    internal static VideoFrameSampler Create(double? targetFramesPerSecond)
    {
        if (targetFramesPerSecond is not double target)
            return new VideoFrameSampler(0, 0);

        string invariant = target.ToString("R", CultureInfo.InvariantCulture);
        try
        {
            ParseDecimalRational(invariant, out long framesNumerator, out long framesDenominator);
            long intervalNumerator = framesDenominator;
            long intervalDenominator = framesNumerator;
            Reduce(ref intervalNumerator, ref intervalDenominator);
            return new VideoFrameSampler(intervalNumerator, intervalDenominator);
        }
        catch (Exception error) when (error is OverflowException or FormatException or DivideByZeroException)
        {
            throw FormatError(error);
        }
    }

    internal VideoFrameSampler CreateEpochSampler() => IsEnabled
        ? new VideoFrameSampler(_intervalNumerator, _intervalDenominator)
        : new VideoFrameSampler(0, 0);

    internal bool Select(in YoloVideoFrameInfo frame)
    {
        if (!IsEnabled)
            return true;
        if (_clock == SamplingClock.Unselected)
            return SelectFirst(frame);

        try
        {
            if (_clock == SamplingClock.PresentationTimestamp)
                return SelectLaterPresentation(frame);
            return SelectLaterArrival(frame);
        }
        catch (Exception error) when (error is OverflowException or FormatException)
        {
            throw FormatError(error);
        }
    }

    // Arrival-based sampling depends on when the converted RGB owner becomes ready.
    // For PTS we can commit a rejected slot without converting. Selected slots are
    // committed by Select only after the session has checked the owner's age.
    internal bool TrySkipPresentation(in YoloVideoFrameInfo frame)
    {
        if (_clock != SamplingClock.PresentationTimestamp)
            return false;

        try
        {
            if (PresentationSlot(frame) >= _nextSlot)
                return false;
            _lastPosition = frame.PresentationTimestamp!.Value.EpochValue;
            return true;
        }
        catch (OverflowException error)
        {
            throw FormatError(error);
        }
    }

    private bool SelectFirst(in YoloVideoFrameInfo frame)
    {
        if (frame.PresentationTimestamp is YoloVideoTimestamp timestamp)
        {
            if (timestamp.EpochValue != 0)
                throw FormatError();
            _clock = SamplingClock.PresentationTimestamp;
            _originPosition = timestamp.EpochValue;
            _lastPosition = timestamp.EpochValue;
            _timeBaseNumerator = timestamp.TimeBaseNumerator;
            _timeBaseDenominator = timestamp.TimeBaseDenominator;
        }
        else
        {
            _clock = SamplingClock.MonotonicArrival;
            _originPosition = frame.MonotonicArrivalTicks;
            _lastPosition = frame.MonotonicArrivalTicks;
        }

        return true;
    }

    private bool SelectLaterPresentation(in YoloVideoFrameInfo frame)
    {
        long slot = PresentationSlot(frame);
        _lastPosition = frame.PresentationTimestamp!.Value.EpochValue;
        return Advance(slot);
    }

    private long PresentationSlot(in YoloVideoFrameInfo frame)
    {
        if (frame.PresentationTimestamp is not YoloVideoTimestamp timestamp ||
            timestamp.EpochValue <= _lastPosition ||
            timestamp.TimeBaseNumerator != _timeBaseNumerator ||
            timestamp.TimeBaseDenominator != _timeBaseDenominator)
            throw FormatError();

        long positionDelta = checked(timestamp.EpochValue - _originPosition);
        Int128 weightedPosition = (Int128)positionDelta * _timeBaseNumerator;
        return DivideFloor(
            weightedPosition, _intervalDenominator,
            (Int128)_timeBaseDenominator * _intervalNumerator);
    }

    private bool SelectLaterArrival(in YoloVideoFrameInfo frame)
    {
        if (frame.PresentationTimestamp is not null ||
            frame.MonotonicArrivalTicks < _lastPosition)
            throw FormatError();

        long positionDelta = checked(frame.MonotonicArrivalTicks - _originPosition);
        long slot = DivideFloor(
            positionDelta, _intervalDenominator,
            (Int128)Stopwatch.Frequency * _intervalNumerator);
        _lastPosition = frame.MonotonicArrivalTicks;
        return Advance(slot);
    }

    private bool Advance(long currentSlot)
    {
        if (currentSlot < _nextSlot)
            return false;
        _nextSlot = checked(currentSlot + 1);
        return true;
    }

    private static long DivideFloor(Int128 position, long rate, Int128 denominator)
    {
        if (denominator <= 0 || position < 0)
            throw FormatError();
        // Decimal FPS (e.g. 30000 / 1001) may have a 16-digit numerator.
        // Use arbitrary precision only for products wider than 128 bits.
        if (position > Int128.MaxValue / rate)
            return checked((long)((BigInteger)position * rate / (BigInteger)denominator));
        return checked((long)(position * rate / denominator));
    }

    private static void ParseDecimalRational(
        string value,
        out long numerator,
        out long denominator)
    {
        int exponentIndex = value.IndexOfAny(['e', 'E']);
        string mantissa = exponentIndex >= 0 ? value[..exponentIndex] : value;
        int exponent = exponentIndex >= 0
            ? int.Parse(value[(exponentIndex + 1)..], CultureInfo.InvariantCulture)
            : 0;
        int decimalIndex = mantissa.IndexOf('.', StringComparison.Ordinal);
        int fractionalDigits = decimalIndex >= 0
            ? mantissa.Length - decimalIndex - 1
            : 0;
        string digits = mantissa.Replace(".", string.Empty, StringComparison.Ordinal);
        BigInteger coefficient = BigInteger.Parse(
            digits,
            NumberStyles.None,
            CultureInfo.InvariantCulture);
        int scale = checked(fractionalDigits - exponent);
        BigInteger rationalNumerator = coefficient;
        BigInteger rationalDenominator = BigInteger.One;
        if (scale >= 0)
            rationalDenominator = BigInteger.Pow(10, scale);
        else
            rationalNumerator *= BigInteger.Pow(10, -scale);

        if (rationalNumerator <= 0 ||
            rationalNumerator > long.MaxValue ||
            rationalDenominator > long.MaxValue)
            throw new OverflowException();
        numerator = checked((long)rationalNumerator);
        denominator = checked((long)rationalDenominator);
        Reduce(ref numerator, ref denominator);
    }

    private static void Reduce(ref long numerator, ref long denominator)
    {
        long divisor = GreatestCommonDivisor(numerator, denominator);
        numerator /= divisor;
        denominator /= divisor;
    }

    private static long GreatestCommonDivisor(long left, long right)
    {
        while (right != 0)
        {
            long remainder = left % right;
            left = right;
            right = remainder;
        }
        return left > 0 ? left : 1;
    }

    private static YoloVideoSourceException FormatError(Exception? inner = null)
    {
        _ = inner;
        return new YoloVideoSourceException(YoloVideoSourceError.FormatError, false);
    }

    private enum SamplingClock
    {
        Unselected,
        PresentationTimestamp,
        MonotonicArrival,
    }
}
