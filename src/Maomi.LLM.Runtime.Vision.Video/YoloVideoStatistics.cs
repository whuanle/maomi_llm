namespace Maomi.LLM.Runtime.Models.Vision.Video;

public sealed record YoloVideoStatistics(
    long FramesRead,
    long FramesSelected,
    long FramesProcessed,
    long FramesDroppedByRate,
    long FramesDroppedByQueue,
    long FramesDroppedByAge,
    long FramesDroppedByReconnect,
    long DecodeFailures,
    long ReconnectAttempts,
    long Reconnects,
    int CurrentOwnedFrames,
    long CurrentOwnedBytes,
    int PeakOwnedFrames,
    long PeakOwnedBytes)
{
    /// <summary>Completed Detect calls, including results discarded after a reconnect.</summary>
    public long FramesInferred { get; init; }

    /// <summary>From the first reconnect attempt to the next successful source connection.</summary>
    public TimeSpan? LastReconnectDuration { get; init; }

    /// <summary>Fraction of read frames that produced a detection event.</summary>
    public double DetectionCoverage => FramesRead > 0 ? (double)FramesProcessed / FramesRead : 0;
}
