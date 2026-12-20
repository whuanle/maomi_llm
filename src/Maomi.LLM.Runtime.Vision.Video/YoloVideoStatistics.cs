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
    long PeakOwnedBytes);
