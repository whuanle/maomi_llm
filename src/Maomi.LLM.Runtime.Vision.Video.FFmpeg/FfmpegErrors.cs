using Maomi.LLM.Runtime.Models.Vision.Video;

namespace Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

public sealed class FfmpegVideoException : YoloVideoSourceException
{
    public FfmpegVideoException(
        int nativeStatus,
        YoloVideoSourceError error,
        bool isRetryable)
        : base(error, isRetryable)
    {
        NativeStatus = nativeStatus;
    }

    public int NativeStatus { get; }

    public override string Message =>
        $"FFmpeg video source error: {Error}; nativeStatus={NativeStatus}; retryable={IsRetryable}.";
}

internal static class FfmpegErrors
{
    internal const int EndOfFile = -541478725;

    internal static FfmpegVideoException InvalidArgument() =>
        new(0, YoloVideoSourceError.InvalidArgument, isRetryable: false);

    internal static FfmpegVideoException AbiMismatch() =>
        new(0, YoloVideoSourceError.AbiMismatch, isRetryable: false);

    internal static FfmpegVideoException Demux(int status)
    {
        YoloVideoSourceError error = status switch
        {
            -13 or -540094516 or -540225588 or -825242872 or -858797304 =>
                YoloVideoSourceError.AuthenticationError,
            -12 or -28 or -75 => YoloVideoSourceError.LimitExceeded,
            -2 or -5 or -16 or -30 or -32 or -101 or -103 or -104 or -110 or
                -111 or -112 or -113 or -10050 or -10051 or -10052 or -10053 or
                -10054 or -10057 or -10060 or -10061 or -10064 =>
                YoloVideoSourceError.IoError,
            -22 or -1094995529 => YoloVideoSourceError.FormatError,
            -95 or -1414484560 or -542266451 or -541279556 or -542395718 =>
                YoloVideoSourceError.Unsupported,
            _ => YoloVideoSourceError.InternalError,
        };
        return new FfmpegVideoException(status, error, isRetryable: false);
    }

    internal static bool TryGetRtspReconnectReason(
        FfmpegVideoException error,
        bool opening,
        out YoloVideoReconnectReason reason)
    {
        if (error.Error == YoloVideoSourceError.IoError)
        {
            reason = YoloVideoReconnectReason.NetworkIo;
            return true;
        }
        if (error.Error == YoloVideoSourceError.Timeout)
        {
            reason = opening
                ? YoloVideoReconnectReason.OpenTimeout
                : YoloVideoReconnectReason.ReadTimeout;
            return true;
        }
        reason = YoloVideoReconnectReason.None;
        return false;
    }

    internal static FfmpegVideoException ReconnectAttemptsExceeded(int status) =>
        new(status, YoloVideoSourceError.ReconnectAttemptsExceeded, isRetryable: false);
}
