using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static unsafe partial class SwScaleNative
{
    [LibraryImport("swscale-8", EntryPoint = "swscale_version")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial uint Version();

    [LibraryImport("swscale-8", EntryPoint = "swscale_configuration")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial byte* Configuration();

    [LibraryImport("swscale-8", EntryPoint = "swscale_license")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial byte* License();

    [LibraryImport("swscale-8", EntryPoint = "sws_getContext")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint GetContext(
        int sourceWidth,
        int sourceHeight,
        int sourceFormat,
        int destinationWidth,
        int destinationHeight,
        int destinationFormat,
        int flags,
        nint sourceFilter,
        nint destinationFilter,
        double* parameters);

    [LibraryImport("swscale-8", EntryPoint = "sws_getCachedContext")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint GetCachedContext(
        nint context,
        int sourceWidth,
        int sourceHeight,
        int sourceFormat,
        int destinationWidth,
        int destinationHeight,
        int destinationFormat,
        int flags,
        nint sourceFilter,
        nint destinationFilter,
        double* parameters);

    [LibraryImport("swscale-8", EntryPoint = "sws_freeContext")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void FreeContext(nint context);

    [LibraryImport("swscale-8", EntryPoint = "sws_scale")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int Scale(
        SwsContextHandle context,
        byte** source,
        int* sourceStride,
        int sourceSliceY,
        int sourceSliceHeight,
        byte** destination,
        int* destinationStride);
}
