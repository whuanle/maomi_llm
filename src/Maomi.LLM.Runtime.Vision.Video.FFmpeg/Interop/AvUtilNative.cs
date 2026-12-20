using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static unsafe partial class AvUtilNative
{
    [LibraryImport("avutil-59", EntryPoint = "avutil_version")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial uint Version();

    [LibraryImport("avutil-59", EntryPoint = "avutil_configuration")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial byte* Configuration();

    [LibraryImport("avutil-59", EntryPoint = "avutil_license")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial byte* License();

    [LibraryImport("avutil-59", EntryPoint = "av_dict_set")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int SetDictionaryValue(
        nint* dictionary,
        byte* key,
        byte* value,
        int flags);

    [LibraryImport("avutil-59", EntryPoint = "av_dict_free")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void FreeDictionary(nint* dictionary);

    [LibraryImport("avutil-59", EntryPoint = "av_frame_alloc")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial nint AllocFrame();

    [LibraryImport("avutil-59", EntryPoint = "av_frame_free")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void FreeFrame(nint* frame);

    [LibraryImport("avutil-59", EntryPoint = "av_frame_unref")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial void UnrefFrame(AvFrameHandle frame);

    [LibraryImport("avutil-59", EntryPoint = "av_display_rotation_get")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial double GetDisplayRotation(int* matrix);

    [LibraryImport("avutil-59", EntryPoint = "av_opt_set")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int SetOption(
        nint obj,
        byte* name,
        byte* value,
        int searchFlags);

    [LibraryImport("avutil-59", EntryPoint = "av_rescale_q")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial long RescaleQ(
        long value,
        AvRational source,
        AvRational destination);

    [LibraryImport("avutil-59", EntryPoint = "av_strerror")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    internal static partial int GetErrorText(
        int error,
        byte* destination,
        nuint destinationBytes);
}
