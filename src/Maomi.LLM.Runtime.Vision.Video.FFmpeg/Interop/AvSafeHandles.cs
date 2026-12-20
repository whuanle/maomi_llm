using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal sealed unsafe partial class AvFormatContextHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    private static int successfulReleaseCount;
    private bool allocated;

    public AvFormatContextHandle()
        : base(ownsHandle: true)
    {
    }

    internal static AvFormatContextHandle Allocate()
    {
        nint pointer = AllocContext();
        var handle = new AvFormatContextHandle();
        handle.SetHandle(pointer);
        handle.allocated = true;
        return handle;
    }

    internal unsafe int OpenInput(byte* path, nint inputFormat, nint options)
    {
        nint pointer = handle;
        int status = AvFormatNative.OpenInput(&pointer, path, inputFormat, options);
        SetHandle(pointer);
        allocated = false;
        return status;
    }

    internal static int SuccessfulReleaseCount =>
        Volatile.Read(ref successfulReleaseCount);

    protected override bool ReleaseHandle()
    {
        try
        {
            nint pointer = handle;
            if (pointer != 0)
            {
                if (allocated)
                    FreeContext(pointer);
                else
                    AvFormatNative.CloseInput(&pointer);
            }
            Interlocked.Increment(ref successfulReleaseCount);
            return true;
        }
        catch
        {
            return false;
        }
    }

    [LibraryImport("avformat-61", EntryPoint = "avformat_alloc_context")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial nint AllocContext();

    [LibraryImport("avformat-61", EntryPoint = "avformat_free_context")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial void FreeContext(nint context);
}

internal sealed class AvCodecContextHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public AvCodecContextHandle()
        : base(ownsHandle: true)
    {
    }

    internal static AvCodecContextHandle FromOwned(nint pointer)
    {
        var handle = new AvCodecContextHandle();
        handle.SetHandle(pointer);
        return handle;
    }

    protected override unsafe bool ReleaseHandle()
    {
        try
        {
            nint pointer = handle;
            if (pointer != 0)
                AvCodecNative.FreeContext(&pointer);
            return true;
        }
        catch
        {
            return false;
        }
    }
}

internal sealed class AvPacketHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    private static int successfulReleaseCount;

    public AvPacketHandle()
        : base(ownsHandle: true)
    {
    }

    internal static AvPacketHandle FromOwned(nint pointer)
    {
        var handle = new AvPacketHandle();
        handle.SetHandle(pointer);
        return handle;
    }

    internal static AvPacketHandle Allocate()
    {
        nint pointer = AvCodecNative.AllocPacket();
        return FromOwned(pointer);
    }

    internal static int SuccessfulReleaseCount =>
        Volatile.Read(ref successfulReleaseCount);

    protected override unsafe bool ReleaseHandle()
    {
        try
        {
            nint pointer = handle;
            if (pointer != 0)
                AvCodecNative.FreePacket(&pointer);
            Interlocked.Increment(ref successfulReleaseCount);
            return true;
        }
        catch
        {
            return false;
        }
    }
}

internal sealed class AvFrameHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public AvFrameHandle()
        : base(ownsHandle: true)
    {
    }

    internal static AvFrameHandle FromOwned(nint pointer)
    {
        var handle = new AvFrameHandle();
        handle.SetHandle(pointer);
        return handle;
    }

    internal static AvFrameHandle Allocate()
    {
        nint pointer = AvUtilNative.AllocFrame();
        return FromOwned(pointer);
    }

    protected override unsafe bool ReleaseHandle()
    {
        try
        {
            nint pointer = handle;
            if (pointer != 0)
                AvUtilNative.FreeFrame(&pointer);
            return true;
        }
        catch
        {
            return false;
        }
    }
}

internal sealed class SwsContextHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public SwsContextHandle()
        : base(ownsHandle: true)
    {
    }

    internal static SwsContextHandle FromOwned(nint pointer)
    {
        var handle = new SwsContextHandle();
        handle.SetHandle(pointer);
        return handle;
    }

    protected override bool ReleaseHandle()
    {
        try
        {
            if (handle != 0)
                SwScaleNative.FreeContext(handle);
            return true;
        }
        catch
        {
            return false;
        }
    }
}

internal sealed class AvDictionaryHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public AvDictionaryHandle()
        : base(ownsHandle: true)
    {
    }

    internal static AvDictionaryHandle FromOwned(nint pointer)
    {
        var handle = new AvDictionaryHandle();
        handle.SetHandle(pointer);
        return handle;
    }

    protected override unsafe bool ReleaseHandle()
    {
        try
        {
            nint pointer = handle;
            if (pointer != 0)
                AvUtilNative.FreeDictionary(&pointer);
            return true;
        }
        catch
        {
            return false;
        }
    }
}

internal sealed unsafe class AvInterruptHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public AvInterruptHandle()
        : base(ownsHandle: true)
    {
        nint pointer = (nint)NativeMemory.Alloc(sizeof(int));
        Volatile.Write(ref Unsafe.AsRef<int>((void*)pointer), 0);
        SetHandle(pointer);
    }

    internal void Interrupt() => Write(1, exchange: true);

    internal void Reset() => Write(0, exchange: false);

    internal int Value
    {
        get
        {
            bool acquired = false;
            try
            {
                DangerousAddRef(ref acquired);
                return Volatile.Read(ref Unsafe.AsRef<int>((void*)handle));
            }
            finally
            {
                if (acquired)
                    DangerousRelease();
            }
        }
    }

    private void Write(int value, bool exchange)
    {
        bool acquired = false;
        try
        {
            DangerousAddRef(ref acquired);
            if (exchange)
                Interlocked.Exchange(ref Unsafe.AsRef<int>((void*)handle), value);
            else
                Volatile.Write(ref Unsafe.AsRef<int>((void*)handle), value);
        }
        finally
        {
            if (acquired)
                DangerousRelease();
        }
    }

    protected override bool ReleaseHandle()
    {
        try
        {
            if (handle != 0)
                NativeMemory.Free((void*)handle);
            return true;
        }
        catch
        {
            return false;
        }
    }
}
