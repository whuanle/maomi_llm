namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

internal sealed class FfmpegRtspReconnectPolicy
{
    private readonly int _initialMilliseconds;
    private readonly int _maximumMilliseconds;
    private readonly bool _applyJitter;
    private readonly Func<int, int, int> _jitter;

    internal FfmpegRtspReconnectPolicy(FfmpegRtspOptions options)
        : this(
            options.InitialReconnectDelayMilliseconds,
            options.MaximumReconnectDelayMilliseconds,
            options.ApplyJitter,
            static (minimum, maximum) => Random.Shared.Next(minimum, maximum + 1))
    {
    }

    internal FfmpegRtspReconnectPolicy(
        int initialMilliseconds,
        int maximumMilliseconds,
        bool applyJitter,
        Func<int, int, int>? jitter = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(initialMilliseconds);
        if (maximumMilliseconds < initialMilliseconds || maximumMilliseconds > 5000)
            throw new ArgumentOutOfRangeException(nameof(maximumMilliseconds));
        _initialMilliseconds = initialMilliseconds;
        _maximumMilliseconds = maximumMilliseconds;
        _applyJitter = applyJitter;
        _jitter = jitter ?? (static (minimum, maximum) =>
            Random.Shared.Next(minimum, maximum + 1));
    }

    internal TimeSpan GetDelay(int attempt)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(attempt, 1);
        long delay = _initialMilliseconds;
        for (int exponent = 1; exponent < attempt && delay < _maximumMilliseconds;
            exponent++)
        {
            delay = Math.Min(delay * 2L, _maximumMilliseconds);
        }

        int capped = checked((int)delay);
        if (!_applyJitter || capped == 0)
            return TimeSpan.FromMilliseconds(capped);
        int minimum = capped / 2;
        int selected = _jitter(minimum, capped);
        if (selected < minimum || selected > capped)
            throw new InvalidOperationException("Reconnect jitter selection is out of range.");
        return TimeSpan.FromMilliseconds(selected);
    }
}
