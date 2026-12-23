using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal enum AvMediaType : int
{
    Unknown = -1,
    Video = 0,
}

internal enum AvCodecId : int
{
    H264 = 27,
    Hevc = 173,
}

internal enum AvPixelFormat : int
{
    Yuv420P = 0,
    Rgb24 = 2,
    YuvJ420P = 12,
}

[StructLayout(LayoutKind.Explicit, Size = FfmpegAbiConstants.AvCodecParametersSize,
    Pack = FfmpegAbiConstants.AvCodecParametersAlignment)]
internal partial struct AvCodecParameters
{
    [FieldOffset(FfmpegAbiConstants.AvCodecParametersCodecTypeOffset)]
    internal AvMediaType CodecType;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersCodecIdOffset)]
    internal AvCodecId CodecId;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersCodecTagOffset)]
    internal uint CodecTag;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersExtradataOffset)]
    internal nint ExtraData;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersExtradataSizeOffset)]
    internal int ExtraDataSize;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersCodedSideDataOffset)]
    internal nint CodedSideData;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersNbCodedSideDataOffset)]
    internal int NbCodedSideData;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersFormatOffset)]
    internal int Format;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersBitRateOffset)]
    internal long BitRate;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersWidthOffset)]
    internal int Width;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersHeightOffset)]
    internal int Height;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersSampleAspectRatioOffset)]
    internal AvRational SampleAspectRatio;

    [FieldOffset(FfmpegAbiConstants.AvCodecParametersFramerateOffset)]
    internal AvRational FrameRate;
}

[StructLayout(LayoutKind.Explicit, Size = FfmpegAbiConstants.AvPacketSize,
    Pack = FfmpegAbiConstants.AvPacketAlignment)]
internal partial struct AvPacket
{
    [FieldOffset(FfmpegAbiConstants.AvPacketPtsOffset)]
    internal long Pts;

    [FieldOffset(FfmpegAbiConstants.AvPacketDtsOffset)]
    internal long Dts;

    [FieldOffset(FfmpegAbiConstants.AvPacketDataOffset)]
    internal nint Data;

    [FieldOffset(FfmpegAbiConstants.AvPacketSizeOffset)]
    internal int Size;

    [FieldOffset(FfmpegAbiConstants.AvPacketStreamIndexOffset)]
    internal int StreamIndex;

    [FieldOffset(FfmpegAbiConstants.AvPacketFlagsOffset)]
    internal int Flags;

    [FieldOffset(FfmpegAbiConstants.AvPacketSideDataOffset)]
    internal nint SideData;

    [FieldOffset(FfmpegAbiConstants.AvPacketSideDataElemsOffset)]
    internal int SideDataElements;

    [FieldOffset(FfmpegAbiConstants.AvPacketDurationOffset)]
    internal long Duration;

    [FieldOffset(FfmpegAbiConstants.AvPacketTimeBaseOffset)]
    internal AvRational TimeBase;
}

[StructLayout(LayoutKind.Explicit, Size = FfmpegAbiConstants.AvPacketSideDataSize,
    Pack = FfmpegAbiConstants.AvPacketSideDataAlignment)]
internal partial struct AvPacketSideData
{
    [FieldOffset(FfmpegAbiConstants.AvPacketSideDataDataOffset)]
    internal nint Data;

    [FieldOffset(FfmpegAbiConstants.AvPacketSideDataSizeOffset)]
    internal nuint Size;

    [FieldOffset(FfmpegAbiConstants.AvPacketSideDataTypeOffset)]
    internal FfmpegAbiConstants.AvPacketSideDataType Type;
}

[StructLayout(LayoutKind.Explicit, Size = FfmpegAbiConstants.AvCodecContextSize,
    Pack = FfmpegAbiConstants.AvCodecContextAlignment)]
internal partial struct AvCodecContext
{
    [FieldOffset(FfmpegAbiConstants.AvCodecContextTimeBaseOffset)]
    internal AvRational TimeBase;

    [FieldOffset(FfmpegAbiConstants.AvCodecContextSampleAspectRatioOffset)]
    internal AvRational SampleAspectRatio;

    [FieldOffset(FfmpegAbiConstants.AvCodecContextThreadCountOffset)]
    internal int ThreadCount;
}
