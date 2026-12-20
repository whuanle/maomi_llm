using Microsoft.Win32.SafeHandles;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal sealed class FfmpegSafeHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    private readonly Func<IntPtr, int> _close;
    private readonly Action<IntPtr> _destroy;
    private int _nativeClosed;
    private int _lastCloseStatus = (int)MffStatus.InvalidState;

    private FfmpegSafeHandle()
        : this(IntPtr.Zero, FfmpegNativeMethods.Close, FfmpegNativeMethods.Destroy)
    {
    }

    internal FfmpegSafeHandle(
        IntPtr handle,
        Func<IntPtr, int>? close = null,
        Action<IntPtr>? destroy = null)
        : base(true)
    {
        _close = close ?? FfmpegNativeMethods.Close;
        _destroy = destroy ?? FfmpegNativeMethods.Destroy;
        SetHandle(handle);
    }

    internal bool NativeClosed => Volatile.Read(ref _nativeClosed) != 0;

    internal MffStatus LastCloseStatus =>
        (MffStatus)Volatile.Read(ref _lastCloseStatus);

    internal int CloseAndLatchClosed()
    {
        int status = _close(handle);
        RecordCloseStatus(status);
        return status;
    }

    protected override bool ReleaseHandle()
    {
        if (!NativeClosed)
        {
            int status;
            try
            {
                status = _close(handle);
            }
            catch
            {
                Volatile.Write(ref _lastCloseStatus, (int)MffStatus.InternalError);
                return false;
            }

            RecordCloseStatus(status);
        }

        if (!NativeClosed)
            return false;

        try
        {
            _destroy(handle);
            return true;
        }
        catch
        {
            return false;
        }
    }

    private void RecordCloseStatus(int status)
    {
        Volatile.Write(ref _lastCloseStatus, status);
        if ((MffStatus)status is MffStatus.Ok or MffStatus.InternalError)
            Interlocked.Exchange(ref _nativeClosed, 1);
    }
}
