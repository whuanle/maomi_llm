using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static unsafe class FfmpegInterruptCallback
{
    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    internal static int Interrupt(void* opaque) =>
        Volatile.Read(ref Unsafe.AsRef<int>(opaque)) == 0 ? 0 : 1;
}
