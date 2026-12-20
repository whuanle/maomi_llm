using System.Text.Json.Serialization;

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
