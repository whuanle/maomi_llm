using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

[StructLayout(LayoutKind.Explicit, Size = FfmpegAbiConstants.AvRationalSize,
    Pack = FfmpegAbiConstants.AvRationalAlignment)]
internal partial struct AvRational
{
    [FieldOffset(FfmpegAbiConstants.AvRationalNumOffset)]
    internal int Num;

    [FieldOffset(FfmpegAbiConstants.AvRationalDenOffset)]
    internal int Den;
}

[StructLayout(LayoutKind.Explicit, Size = FfmpegAbiConstants.AvioInterruptCallbackSize,
    Pack = FfmpegAbiConstants.AvioInterruptCallbackAlignment)]
internal partial struct AvioInterruptCallback
{
    [FieldOffset(FfmpegAbiConstants.AvioInterruptCallbackCallbackOffset)]
    internal nint Callback;

    [FieldOffset(FfmpegAbiConstants.AvioInterruptCallbackOpaqueOffset)]
    internal nint Opaque;
}

[StructLayout(LayoutKind.Explicit, Size = FfmpegAbiConstants.AvFormatContextSize,
    Pack = FfmpegAbiConstants.AvFormatContextAlignment)]
internal partial struct AvFormatContext
{
    [FieldOffset(FfmpegAbiConstants.AvFormatContextNbStreamsOffset)]
    internal uint NbStreams;

    [FieldOffset(FfmpegAbiConstants.AvFormatContextStreamsOffset)]
    internal nint Streams;

    [FieldOffset(FfmpegAbiConstants.AvFormatContextUrlOffset)]
    internal nint Url;

    [FieldOffset(FfmpegAbiConstants.AvFormatContextDurationOffset)]
    internal long Duration;

    [FieldOffset(FfmpegAbiConstants.AvFormatContextFlagsOffset)]
    internal int Flags;

    [FieldOffset(FfmpegAbiConstants.AvFormatContextInterruptCallbackOffset)]
    internal AvioInterruptCallback InterruptCallback;
}

[StructLayout(LayoutKind.Explicit, Size = FfmpegAbiConstants.AvStreamSize,
    Pack = FfmpegAbiConstants.AvStreamAlignment)]
internal partial struct AvStream
{
    [FieldOffset(FfmpegAbiConstants.AvStreamIndexOffset)]
    internal int Index;

    [FieldOffset(FfmpegAbiConstants.AvStreamIdOffset)]
    internal int Id;

    [FieldOffset(FfmpegAbiConstants.AvStreamCodecparOffset)]
    internal nint CodecParameters;

    [FieldOffset(FfmpegAbiConstants.AvStreamTimeBaseOffset)]
    internal AvRational TimeBase;

    [FieldOffset(FfmpegAbiConstants.AvStreamStartTimeOffset)]
    internal long StartTime;

    [FieldOffset(FfmpegAbiConstants.AvStreamDurationOffset)]
    internal long Duration;

    [FieldOffset(FfmpegAbiConstants.AvStreamSampleAspectRatioOffset)]
    internal AvRational SampleAspectRatio;

    [FieldOffset(FfmpegAbiConstants.AvStreamAvgFrameRateOffset)]
    internal AvRational AverageFrameRate;

    [FieldOffset(FfmpegAbiConstants.AvStreamSideDataOffset)]
    internal nint SideData;

    [FieldOffset(FfmpegAbiConstants.AvStreamNbSideDataOffset)]
    internal int NbSideData;
}
