using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static unsafe partial class AvFormatNative
{
    [LibraryImport("avformat-61", EntryPoint = "avformat_version")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial uint Version();

    [LibraryImport("avformat-61", EntryPoint = "avformat_configuration")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial byte* Configuration();

    [LibraryImport("avformat-61", EntryPoint = "avformat_license")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial byte* License();

    [LibraryImport("avformat-61", EntryPoint = "avformat_network_init")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int NetworkInit();

    [LibraryImport("avformat-61", EntryPoint = "avformat_network_deinit")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int NetworkDeinit();

    [LibraryImport("avformat-61", EntryPoint = "avformat_alloc_context")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint AllocContext();

    [LibraryImport("avformat-61", EntryPoint = "avformat_free_context")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void FreeContext(nint context);

    [LibraryImport("avformat-61", EntryPoint = "avformat_open_input")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int OpenInput(
        out AvFormatContextHandle context,
        byte* path,
        nint inputFormat,
        nint options);

    [LibraryImport("avformat-61", EntryPoint = "avformat_close_input")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void CloseInput(nint* context);

    [LibraryImport("avformat-61", EntryPoint = "avformat_find_stream_info")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int FindStreamInfo(
        AvFormatContextHandle context,
        nint options);

    [LibraryImport("avformat-61", EntryPoint = "av_find_best_stream")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int FindBestStream(
        AvFormatContextHandle context,
        AvMediaType mediaType,
        int wantedStreamNumber,
        int relatedStream,
        nint decoder,
        int flags);

    [LibraryImport("avformat-61", EntryPoint = "av_read_frame")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int ReadFrame(
        AvFormatContextHandle context,
        AvPacketHandle packet);

    [LibraryImport("avformat-61", EntryPoint = "av_seek_frame")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int SeekFrame(
        AvFormatContextHandle context,
        int streamIndex,
        long timestamp,
        int flags);
}
