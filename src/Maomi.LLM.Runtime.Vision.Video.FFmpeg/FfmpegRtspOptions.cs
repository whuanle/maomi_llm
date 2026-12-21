using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

public sealed record FfmpegRtspOptions
{
    public FfmpegVideoOptions Decoder { get; init; } = new();
    public TimeSpan InitialReconnectDelay { get; init; } = TimeSpan.FromMilliseconds(250);
    public TimeSpan MaximumReconnectDelay { get; init; } = TimeSpan.FromSeconds(5);
    public int MaximumReconnectAttempts { get; init; } = 8;
    public bool ApplyJitter { get; init; } = true;

    internal void Validate()
    {
        if (Decoder is null)
            throw new ArgumentNullException(nameof(Decoder));
        Decoder.Validate();

        int initial = GetMilliseconds(
            InitialReconnectDelay, 0, 5000, nameof(InitialReconnectDelay));
        int maximum = GetMilliseconds(
            MaximumReconnectDelay, 0, 5000, nameof(MaximumReconnectDelay));
        if (maximum < initial)
            throw new ArgumentOutOfRangeException(nameof(MaximumReconnectDelay));
        if (MaximumReconnectAttempts < 1 || MaximumReconnectAttempts > 1000)
            throw new ArgumentOutOfRangeException(nameof(MaximumReconnectAttempts));
    }

    internal int InitialReconnectDelayMilliseconds => GetMilliseconds(
        InitialReconnectDelay, 0, 5000, nameof(InitialReconnectDelay));

    internal int MaximumReconnectDelayMilliseconds => GetMilliseconds(
        MaximumReconnectDelay, 0, 5000, nameof(MaximumReconnectDelay));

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
