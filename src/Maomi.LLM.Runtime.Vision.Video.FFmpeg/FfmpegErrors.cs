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
    internal static FfmpegVideoException InvalidArgument() =>
        new(0, YoloVideoSourceError.InvalidArgument, isRetryable: false);

    internal static FfmpegVideoException AbiMismatch() =>
        new(0, YoloVideoSourceError.AbiMismatch, isRetryable: false);
}
