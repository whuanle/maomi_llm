using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

/// <summary>Opt-in process policy for dedicated Windows inference hosts.</summary>
internal static partial class YoloWindowsScheduling
{
    private const int ProcessPowerThrottling = 4;
    private const uint ExecutionSpeed = 1;

    [StructLayout(LayoutKind.Sequential)]
    private struct PowerState
    {
        public uint Version;
        public uint ControlMask;
        public uint StateMask;
    }

    // This is a host-wide policy. Never set affinity, change priority or touch the
    // timer-resolution policy. The normal library path leaves scheduling to the OS.
    internal static unsafe bool ApplyIfRequested()
    {
        if (!OperatingSystem.IsWindowsVersionAtLeast(10, 0, 16299) ||
            Environment.GetEnvironmentVariable("MAOMI_YOLO_WINDOWS_HIGH_QOS") != "1")
            return false;

        PowerState state = new() { Version = 1 };
        const nint currentProcess = -1;
        if (GetProcessInformation(currentProcess, ProcessPowerThrottling, &state, sizeof(PowerState)) == 0)
            return false;
        state.ControlMask |= ExecutionSpeed;
        state.StateMask &= ~ExecutionSpeed;
        return SetProcessInformation(currentProcess, ProcessPowerThrottling, &state, sizeof(PowerState)) != 0;
    }

    [LibraryImport("kernel32.dll")]
    private static unsafe partial int GetProcessInformation(nint process, int informationClass, PowerState* state, int size);

    [LibraryImport("kernel32.dll")]
    private static unsafe partial int SetProcessInformation(nint process, int informationClass, PowerState* state, int size);
}
