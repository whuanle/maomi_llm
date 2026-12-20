namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

public sealed record FfmpegVideoOptions
{
    public int MaximumWidth { get; init; } = 1920;
    public int MaximumHeight { get; init; } = 1080;
    public long MaximumFrameBytes { get; init; } = 16L << 20;
    public int DecoderThreads { get; init; } = 1;
    public TimeSpan OpenTimeout { get; init; } = TimeSpan.FromSeconds(10);
    public TimeSpan ReadTimeout { get; init; } = TimeSpan.FromSeconds(5);
    public long MaximumProbeBytes { get; init; } = 5_000_000;
    public TimeSpan MaximumAnalyzeDuration { get; init; } = TimeSpan.FromSeconds(5);

    internal void Validate()
    {
        ValidateRange(MaximumWidth, 1, 4096, nameof(MaximumWidth));
        ValidateRange(MaximumHeight, 1, 2160, nameof(MaximumHeight));
        ValidateRange(MaximumFrameBytes, 3, 16L << 20, nameof(MaximumFrameBytes));
        ValidateRange(DecoderThreads, 1, 64, nameof(DecoderThreads));
        _ = GetMilliseconds(OpenTimeout, 1, 300_000, nameof(OpenTimeout));
        _ = GetMilliseconds(ReadTimeout, 1, 300_000, nameof(ReadTimeout));
        ValidateRange(MaximumProbeBytes, 1024, 64L << 20, nameof(MaximumProbeBytes));
        _ = GetMilliseconds(
            MaximumAnalyzeDuration, 1, 30_000, nameof(MaximumAnalyzeDuration));
    }

    internal int OpenTimeoutMilliseconds => GetMilliseconds(
        OpenTimeout, 1, 300_000, nameof(OpenTimeout));

    internal int ReadTimeoutMilliseconds => GetMilliseconds(
        ReadTimeout, 1, 300_000, nameof(ReadTimeout));

    internal int MaximumAnalyzeDurationMilliseconds => GetMilliseconds(
        MaximumAnalyzeDuration, 1, 30_000, nameof(MaximumAnalyzeDuration));

    private static void ValidateRange(long value, long minimum, long maximum, string name)
    {
        if (value < minimum || value > maximum)
            throw new ArgumentOutOfRangeException(name);
    }

    private static int GetMilliseconds(
        TimeSpan value,
        long minimum,
        long maximum,
        string name)
    {
        long ticks = value.Ticks;
        if (ticks % TimeSpan.TicksPerMillisecond != 0)
            throw new ArgumentException("The duration must use whole milliseconds.", name);

        long milliseconds = checked(ticks / TimeSpan.TicksPerMillisecond);
        if (milliseconds < minimum || milliseconds > maximum)
            throw new ArgumentOutOfRangeException(name);
        return checked((int)milliseconds);
    }
}
