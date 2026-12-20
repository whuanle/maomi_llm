namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static class FfmpegAbiConstants
{
    internal const int PointerSize = 8;
    internal const string CallingConvention = "Cdecl";
    internal const string FfmpegVersion = "7.1.1";
    internal const string BuildIdentity = "n7.1.1-5-g276bd388f3-20250331";

    internal const int AvFormatAbiMajor = 61;
    internal const int AvFormatApiVersion = 3999588;
    internal const int AvCodecAbiMajor = 61;
    internal const int AvCodecApiVersion = 4002661;
    internal const int AvUtilAbiMajor = 59;
    internal const int AvUtilApiVersion = 3876708;
    internal const int SwScaleAbiMajor = 8;
    internal const int SwScaleApiVersion = 525156;
    internal const int SwResampleAbiMajor = 5;
    internal const int SwResampleApiVersion = 328548;

    internal const int AvFormatContextSize = 472;
    internal const int AvFormatContextAlignment = 8;
    internal const int AvFormatContextStreamsOffset = 48;
    internal const int AvFormatContextDurationOffset = 104;
    internal const int AvFormatContextInterruptCallbackOffset = 216;

    internal const int AvStreamSize = 232;
    internal const int AvStreamAlignment = 8;
    internal const int AvStreamCodecparOffset = 16;
    internal const int AvStreamTimeBaseOffset = 32;
    internal const int AvStreamDurationOffset = 48;
    internal const int AvStreamAvgFrameRateOffset = 88;
    internal const int AvStreamSampleAspectRatioOffset = 72;

    internal const int AvCodecParametersSize = 176;
    internal const int AvCodecParametersAlignment = 8;
    internal const int AvCodecParametersFormatOffset = 44;
    internal const int AvCodecParametersWidthOffset = 72;
    internal const int AvCodecParametersHeightOffset = 76;
    internal const int AvCodecParametersSampleAspectRatioOffset = 80;

    internal const int AvPacketSize = 104;
    internal const int AvPacketAlignment = 8;
    internal const int AvPacketPtsOffset = 8;
    internal const int AvPacketStreamIndexOffset = 36;
    internal const int AvPacketDurationOffset = 64;

    internal const int AvFrameSize = 440;
    internal const int AvFrameAlignment = 8;
    internal const int AvFrameDataOffset = 0;
    internal const int AvFrameLinesizeOffset = 64;
    internal const int AvFrameWidthOffset = 104;
    internal const int AvFrameHeightOffset = 108;
    internal const int AvFrameFormatOffset = 116;
    internal const int AvFramePtsOffset = 136;
    internal const int AvFrameBestEffortTimestampOffset = 320;

    internal const int AvCodecContextSize = 864;
    internal const int AvCodecContextAlignment = 8;
    internal const int AvCodecContextTimeBaseOffset = 84;
    internal const int AvCodecContextSampleAspectRatioOffset = 132;
    internal const int AvCodecContextThreadCountOffset = 656;

    internal const int AvRationalSize = 8;
    internal const int AvRationalAlignment = 4;
    internal const int AvRationalNumOffset = 0;
    internal const int AvRationalDenOffset = 4;

    internal const int AvioInterruptCallbackSize = 16;
    internal const int AvioInterruptCallbackAlignment = 8;
    internal const int AvioInterruptCallbackCallbackOffset = 0;
    internal const int AvioInterruptCallbackOpaqueOffset = 8;
}
