using System.Text.Json.Serialization;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Runtime.Models.Vision.Video;

public readonly record struct YoloVideoTimestamp(
    long RawValue,
    long EpochValue,
    int TimeBaseNumerator,
    int TimeBaseDenominator)
{
    public double SecondsFromEpoch =>
        (double)EpochValue * TimeBaseNumerator / TimeBaseDenominator;
}

public readonly record struct YoloVideoGeometry(
    int EncodedWidth,
    int EncodedHeight,
    int DisplayWidth,
    int DisplayHeight,
    int DecodedWidth,
    int DecodedHeight,
    int StrideBytes,
    int RotationDegrees,
    int SampleAspectRatioNumerator,
    int SampleAspectRatioDenominator)
{
    public long PixelExtentBytes =>
        (long)(DecodedHeight - 1) * StrideBytes + (long)DecodedWidth * 3;
}

public readonly record struct YoloVideoFrameInfo(
    long SequenceNumber,
    long ConnectionEpoch,
    YoloVideoTimestamp? PresentationTimestamp,
    long MonotonicArrivalTicks,
    YoloVideoGeometry Geometry);

public sealed record YoloVideoSourceInfo(
    YoloVideoGeometry Geometry,
    long MaximumFrameBytes,
    double? NominalFramesPerSecond,
    TimeSpan? Duration);

public enum YoloVideoReadKind
{
    Frame,
    Connected,
    Reconnecting,
    Reconnected,
    EndOfStream,
}

[JsonConverter(typeof(JsonStringEnumConverter<YoloVideoReconnectReason>))]
public enum YoloVideoReconnectReason
{
    None,
    NetworkIo,
    ReadTimeout,
    OpenTimeout,
    EndOfStream,
}

public readonly record struct YoloVideoSourceTransition(
    YoloVideoReadKind Kind,
    long ConnectionEpoch,
    int Attempt,
    YoloVideoReconnectReason Reason,
    TimeSpan RetryDelay);

public sealed class YoloVideoReadResult
{
    private YoloVideoReadResult(
        YoloVideoReadKind kind,
        YoloVideoFrame? frame,
        YoloVideoSourceTransition? transition)
    {
        Kind = kind;
        Frame = frame;
        Transition = transition;
    }

    public YoloVideoReadKind Kind { get; }
    public YoloVideoFrame? Frame { get; }
    public YoloVideoSourceTransition? Transition { get; }

    public static YoloVideoReadResult FromFrame(YoloVideoFrame frame)
    {
        ArgumentNullException.ThrowIfNull(frame);
        return new YoloVideoReadResult(YoloVideoReadKind.Frame, frame, null);
    }

    public static YoloVideoReadResult FromTransition(
        YoloVideoSourceTransition transition)
    {
        if (transition.Kind is not (
            YoloVideoReadKind.Connected or
            YoloVideoReadKind.Reconnecting or
            YoloVideoReadKind.Reconnected))
            throw new ArgumentOutOfRangeException(
                nameof(transition),
                transition.Kind,
                "Read transitions must be Connected, Reconnecting, or Reconnected.");

        return new YoloVideoReadResult(transition.Kind, null, transition);
    }

    public static YoloVideoReadResult EndOfStream { get; } =
        new(YoloVideoReadKind.EndOfStream, null, null);
}

public interface IYoloVideoSource : IAsyncDisposable
{
    YoloVideoSourceInfo Info { get; }

    ValueTask<YoloVideoReadResult> ReadAsync(
        CancellationToken cancellationToken = default);
}

// Native decoders can inspect a decoded frame before renting an RGB owner. The
// source holds the AVFrame reference through admission, and releases it on every exit.
internal interface IDecodedVideoSource
{
    ValueTask<YoloVideoReadResult> ReadAsync(
        IVideoFrameAdmission admission, CancellationToken cancellationToken);
}

internal interface IVideoFrameAdmission
{
    bool SkipPresentationFrame(in YoloVideoFrameInfo info);
    YoloVideoGeometry RequestedGeometry { get; }
    ValueTask ReserveAsync(YoloVideoGeometry geometry, CancellationToken sourceDisposal);
}

public enum YoloVideoSourceError
{
    InvalidArgument,
    AbiMismatch,
    InvalidState,
    IoError,
    AuthenticationError,
    Unsupported,
    UnsupportedFormatChange,
    FormatError,
    DecodeError,
    Timeout,
    LimitExceeded,
    InternalError,
    ContractViolation,
    ReconnectAttemptsExceeded,
}

public class YoloVideoSourceException : Exception
{
    public YoloVideoSourceException(
        YoloVideoSourceError error,
        bool isRetryable)
        : base($"Yolo video source error: {error}; retryable={isRetryable}.")
    {
        Error = error;
        IsRetryable = isRetryable;
    }

    public YoloVideoSourceError Error { get; }
    public bool IsRetryable { get; }
}

public enum YoloVideoMode
{
    Offline,
    Live,
}

public enum YoloVideoOverflowPolicy
{
    Block,
    DropOldest,
}

public enum YoloVideoEventKind
{
    Frame,
    Transition,
}

public sealed record YoloVideoFrameResult(
    YoloVideoFrameInfo Frame,
    YoloBox[] Boxes,
    TimeSpan QueueDelay,
    TimeSpan ProcessingDuration,
    TimeSpan DetectDuration,
    long FramesDroppedBefore);

public sealed class YoloVideoEvent
{
    private YoloVideoEvent(
        YoloVideoEventKind kind,
        YoloVideoFrameResult? frame,
        YoloVideoSourceTransition? transition)
    {
        Kind = kind;
        Frame = frame;
        Transition = transition;
    }

    public YoloVideoEventKind Kind { get; }
    public YoloVideoFrameResult? Frame { get; }
    public YoloVideoSourceTransition? Transition { get; }

    public static YoloVideoEvent FromFrame(YoloVideoFrameResult frame)
    {
        ArgumentNullException.ThrowIfNull(frame);
        return new YoloVideoEvent(YoloVideoEventKind.Frame, frame, null);
    }

    public static YoloVideoEvent FromTransition(
        YoloVideoSourceTransition transition)
    {
        if (transition.Kind is not (
            YoloVideoReadKind.Connected or
            YoloVideoReadKind.Reconnecting or
            YoloVideoReadKind.Reconnected))
            throw new ArgumentOutOfRangeException(
                nameof(transition),
                transition.Kind,
                "Event transitions must be Connected, Reconnecting, or Reconnected.");

        return new YoloVideoEvent(YoloVideoEventKind.Transition, null, transition);
    }
}
