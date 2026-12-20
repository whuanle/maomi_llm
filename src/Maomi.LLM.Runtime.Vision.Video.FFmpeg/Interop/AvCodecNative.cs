using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static unsafe partial class AvCodecNative
{
    [LibraryImport("avcodec-61", EntryPoint = "avcodec_version")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial uint Version();

    [LibraryImport("avcodec-61", EntryPoint = "avcodec_configuration")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial byte* Configuration();

    [LibraryImport("avcodec-61", EntryPoint = "avcodec_license")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial byte* License();

    [LibraryImport("avcodec-61", EntryPoint = "avcodec_find_decoder")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint FindDecoder(AvCodecId codecId);

    [LibraryImport("avcodec-61", EntryPoint = "avcodec_alloc_context3")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint AllocContext(nint codec);

    [LibraryImport("avcodec-61", EntryPoint = "avcodec_free_context")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void FreeContext(nint* context);

    [LibraryImport("avcodec-61", EntryPoint = "avcodec_parameters_to_context")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int ParametersToContext(
        AvCodecContextHandle context,
        nint parameters);

    [LibraryImport("avcodec-61", EntryPoint = "avcodec_open2")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int Open(
        AvCodecContextHandle context,
        nint codec,
        nint options);

    [LibraryImport("avcodec-61", EntryPoint = "avcodec_flush_buffers")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void FlushBuffers(AvCodecContextHandle context);

    [LibraryImport("avcodec-61", EntryPoint = "avcodec_send_packet")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int SendPacket(
        AvCodecContextHandle context,
        AvPacketHandle? packet);

    [LibraryImport("avcodec-61", EntryPoint = "avcodec_receive_frame")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int ReceiveFrame(
        AvCodecContextHandle context,
        AvFrameHandle frame);

    [LibraryImport("avcodec-61", EntryPoint = "av_packet_alloc")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint AllocPacket();

    [LibraryImport("avcodec-61", EntryPoint = "av_packet_free")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void FreePacket(nint* packet);

    [LibraryImport("avcodec-61", EntryPoint = "av_packet_unref")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void UnrefPacket(AvPacketHandle packet);
}

internal static partial class SwResampleProbeNative
{
    [LibraryImport("swresample-5", EntryPoint = "swresample_version")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial uint Version();
}
