using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static unsafe partial class FfmpegNativeMethods
{
    private const string LibraryName = "maomi_ffmpeg";

    [LibraryImport(LibraryName, EntryPoint = "mff_get_build_info")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int GetBuildInfo(out MffBuildInfo info);

    [LibraryImport(LibraryName, EntryPoint = "mff_create")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int Create(
        in MffDecoderOptions options, out IntPtr handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_open_file")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int OpenFile(
        FfmpegSafeHandle handle, byte* pathUtf8, uint pathBytes,
        out MffSourceInfo info);

    [LibraryImport(LibraryName, EntryPoint = "mff_open_rtsp")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int OpenRtsp(
        FfmpegSafeHandle handle, byte* uriUtf8, uint uriBytes,
        out MffSourceInfo info);

    [LibraryImport(LibraryName, EntryPoint = "mff_read_rgb24")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int ReadRgb24(
        FfmpegSafeHandle handle, byte* destination, ulong destinationBytes,
        out MffFrameInfo info);

    [LibraryImport(LibraryName, EntryPoint = "mff_cancel")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int Cancel(FfmpegSafeHandle handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_close")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int Close(IntPtr handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_destroy")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial void Destroy(IntPtr handle);

    [LibraryImport(LibraryName, EntryPoint = "mff_last_error")]
    [UnmanagedCallConv(CallConvs = new[] { typeof(CallConvCdecl) })]
    internal static partial int LastError(
        FfmpegSafeHandle handle, byte* destination, uint destinationBytes,
        out uint requiredBytes, out uint writtenBytes);
}
