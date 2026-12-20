using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

[StructLayout(LayoutKind.Explicit, Size = FfmpegAbiConstants.AvFrameSize,
    Pack = FfmpegAbiConstants.AvFrameAlignment)]
internal unsafe partial struct AvFrame
{
    [FieldOffset(FfmpegAbiConstants.AvFrameDataOffset)]
    internal fixed byte Data[64];

    [FieldOffset(FfmpegAbiConstants.AvFrameLinesizeOffset)]
    internal fixed byte LineSize[32];

    [FieldOffset(FfmpegAbiConstants.AvFrameExtendedDataOffset)]
    internal nint ExtendedData;

    [FieldOffset(FfmpegAbiConstants.AvFrameWidthOffset)]
    internal int Width;

    [FieldOffset(FfmpegAbiConstants.AvFrameHeightOffset)]
    internal int Height;

    [FieldOffset(FfmpegAbiConstants.AvFrameFormatOffset)]
    internal int Format;

    [FieldOffset(FfmpegAbiConstants.AvFrameSampleAspectRatioOffset)]
    internal AvRational SampleAspectRatio;

    [FieldOffset(FfmpegAbiConstants.AvFramePtsOffset)]
    internal long Pts;

    [FieldOffset(FfmpegAbiConstants.AvFrameFlagsOffset)]
    internal int Flags;

    [FieldOffset(FfmpegAbiConstants.AvFrameBestEffortTimestampOffset)]
    internal long BestEffortTimestamp;

    [FieldOffset(FfmpegAbiConstants.AvFrameDurationOffset)]
    internal long Duration;
}
