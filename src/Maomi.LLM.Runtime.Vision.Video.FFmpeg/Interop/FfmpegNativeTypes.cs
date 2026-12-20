using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static class FfmpegAbi
{
    internal const uint Version = 1;
}

internal enum MffStatus : int
{
    Ok = 0,
    EndOfStream = 1,
    BufferTooSmall = 2,
    Cancelled = -1,
    InvalidArgument = -2,
    AbiMismatch = -3,
    InvalidState = -4,
    IoError = -5,
    AuthenticationError = -6,
    Unsupported = -7,
    FormatError = -8,
    DecodeError = -9,
    Timeout = -10,
    LimitExceeded = -11,
    InternalError = -12,
}

[Flags]
internal enum MffOutputFlags : uint
{
    Upright = 0x1,
    Rgb24 = 0x2,
    UprightDisplayRgb24 = 0x3,
}

internal static class MffCodecs
{
    internal const int H264 = 1;
    internal const int Hevc = 2;
}

[Flags]
internal enum MffSourceFlags : uint
{
    HasDuration = 0x1,
    HasNominalFps = 0x2,
}

[Flags]
internal enum MffFrameFlags : uint
{
    HasPts = 0x1,
    IsKeyFrame = 0x2,
}

[Flags]
internal enum MffBuildFlags : uint
{
    LgplShared = 0x1,
    NoPrograms = 0x2,
    Reproducible = 0x4,
}

[StructLayout(LayoutKind.Sequential, Pack = 8)]
internal struct MffDecoderOptions
{
    internal uint abi_version;
    internal uint struct_size;
    internal int maximum_width;
    internal int maximum_height;
    internal ulong maximum_frame_bytes;
    internal int decoder_threads;
    internal uint flags;
    internal ulong open_timeout_ms;
    internal ulong read_timeout_ms;
    internal ulong maximum_probe_bytes;
    internal ulong maximum_analyze_duration_ms;
}

[StructLayout(LayoutKind.Sequential, Pack = 8)]
internal struct MffSourceInfo
{
    internal uint abi_version;
    internal uint struct_size;
    internal int codec;
    internal uint flags;
    internal int encoded_width;
    internal int encoded_height;
    internal int display_width;
    internal int display_height;
    internal int decoded_width;
    internal int decoded_height;
    internal int stride_bytes;
    internal int rotation_degrees;
    internal int sar_numerator;
    internal int sar_denominator;
    internal int time_base_numerator;
    internal int time_base_denominator;
    internal long duration_ticks;
    internal int nominal_fps_numerator;
    internal int nominal_fps_denominator;
    internal ulong frame_bytes;
}

[StructLayout(LayoutKind.Sequential, Pack = 8)]
internal struct MffFrameInfo
{
    internal uint abi_version;
    internal uint struct_size;
    internal long pts_raw;
    internal long pts_epoch;
    internal uint flags;
    internal int decoded_width;
    internal int decoded_height;
    internal int stride_bytes;
    internal ulong pixel_bytes;
}

[StructLayout(LayoutKind.Sequential, Pack = 8)]
internal unsafe struct MffBuildInfo
{
    internal uint abi_version;
    internal uint struct_size;
    internal uint shim_major;
    internal uint shim_minor;
    internal uint shim_patch;
    internal uint reserved;
    internal fixed byte ffmpeg_version[64];
    internal fixed byte source_revision[64];
    internal fixed byte compiler_id[64];
    internal fixed byte build_profile_sha256[65];
    internal uint flags;
}
