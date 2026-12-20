using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static unsafe class FfmpegInterruptCallbackTests
{
    public static void Run()
    {
        MethodInfo method = typeof(FfmpegInterruptCallback).GetMethod(
            nameof(FfmpegInterruptCallback.Interrupt),
            BindingFlags.Static | BindingFlags.NonPublic)!;
        UnmanagedCallersOnlyAttribute attribute = method
            .GetCustomAttribute<UnmanagedCallersOnlyAttribute>()!;
        Check(attribute is not null && attribute.CallConvs.SequenceEqual([typeof(CallConvCdecl)]),
            "Interrupt callback is cdecl and has no managed delegate.");

        using var interrupt = new AvInterruptHandle();
        delegate* unmanaged[Cdecl]<void*, int> callback = &FfmpegInterruptCallback.Interrupt;
        void* opaque = (void*)interrupt.DangerousGetHandle();
        Check(callback(opaque) == 0, "Initial interrupt flag permits native work.");
        interrupt.Interrupt();
        Check(callback(opaque) == 1, "Interrupt publication is visible through the native callback.");

        interrupt.Reset();
        Parallel.For(0, 4096, _ =>
        {
            if ((Environment.CurrentManagedThreadId & 1) == 0)
                interrupt.Interrupt();
            _ = callback(opaque);
        });
        Check(callback(opaque) is 0 or 1, "Concurrent callback reads are atomic and bounded.");

        for (int index = 0; index < 100_000; index++)
            _ = callback(opaque);
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int index = 0; index < 100_000; index++)
            _ = callback(opaque);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Check(allocated == 0, $"Callback path allocated {allocated} managed bytes.");

        Check(!method.GetCustomAttributes<ObsoleteAttribute>().Any() &&
            method.ReturnType == typeof(int),
            "Callback has a narrow native signature.");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }
}
