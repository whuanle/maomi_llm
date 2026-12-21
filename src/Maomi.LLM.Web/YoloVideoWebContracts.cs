using System.Text.Json.Serialization;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Web;

[JsonUnmappedMemberHandling(JsonUnmappedMemberHandling.Disallow)]
public sealed record YoloVideoSourceConfigurationFile(
    YoloVideoSourceConfiguration[] Sources);

[JsonUnmappedMemberHandling(JsonUnmappedMemberHandling.Disallow)]
public sealed record YoloVideoSourceConfiguration(
    string Id,
    string Model,
    string Uri,
    double? TargetFps = null,
    int MaximumFrameAgeMilliseconds = 750,
    int OpenTimeoutMilliseconds = 10_000,
    int ReadTimeoutMilliseconds = 5_000,
    int InitialReconnectDelayMilliseconds = 250,
    int MaximumReconnectDelayMilliseconds = 5_000,
    int MaximumReconnectAttempts = 8,
    bool ApplyJitter = true);

[JsonConverter(typeof(JsonStringEnumConverter<YoloVideoJobState>))]
public enum YoloVideoJobState
{
    Queued,
    Starting,
    Running,
    Reconnecting,
    Stopping,
    StopDeadlineExceeded,
    Stopped,
    LimitExceeded,
    Cancelled,
    Failed,
}

public sealed record YoloVideoWebError(string Code, bool Retryable);

public sealed record YoloVideoWebStatistics(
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

public sealed record YoloVideoStreamJob(
    string JobId,
    string SourceId,
    string Model,
    YoloVideoJobState State,
    long ConnectionEpoch,
    int ReconnectAttempt,
    YoloVideoWebStatistics Statistics,
    DateTimeOffset QueuedAt,
    DateTimeOffset? TerminalAt,
    YoloVideoWebError? Error);

public sealed record YoloVideoStreamStartRequest(string SourceId);
public sealed record YoloVideoStreamListResponse(YoloVideoStreamJob[] Jobs);

public sealed record YoloVideoSseFrameData(
    long SequenceNumber,
    long Epoch,
    double? PresentationSeconds,
    YoloBox[] Boxes);

public sealed record YoloVideoSseStateData(
    YoloVideoJobState State,
    long Epoch,
    int Attempt,
    YoloVideoReconnectReason? Reason,
    int? RetryDelayMilliseconds);

public sealed record YoloVideoSseCompleteData(
    YoloVideoJobState State,
    YoloVideoWebStatistics Statistics);

public sealed record YoloVideoSseErrorData(
    YoloVideoJobState State,
    YoloVideoWebError Error);

public sealed record YoloVideoNdjsonFrame(
    string Kind,
    long SequenceNumber,
    long Epoch,
    double? PresentationSeconds,
    YoloBox[] Boxes);

public sealed record YoloVideoNdjsonComplete(
    string Kind,
    YoloVideoWebStatistics Statistics);

public sealed record YoloVideoNdjsonError(
    string Kind,
    YoloVideoWebError Error);

internal static class YoloVideoWebContractMapping
{
    internal static YoloVideoWebStatistics From(YoloVideoStatistics statistics) => new(
        statistics.FramesRead,
        statistics.FramesSelected,
        statistics.FramesProcessed,
        statistics.FramesDroppedByRate,
        statistics.FramesDroppedByQueue,
        statistics.FramesDroppedByAge,
        statistics.FramesDroppedByReconnect,
        statistics.DecodeFailures,
        statistics.ReconnectAttempts,
        statistics.Reconnects,
        statistics.CurrentOwnedFrames,
        statistics.CurrentOwnedBytes,
        statistics.PeakOwnedFrames,
        statistics.PeakOwnedBytes);

    internal static YoloVideoWebStatistics Empty { get; } = new(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
}
