using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Models.Decision.VerdictSmall;

// Prefer performance cores only while executing synchronous model work.
// Respect host CPU sets, affinity masks and multi-group configurations.
internal readonly unsafe ref struct PerformanceCoreScope
{
    private static readonly uint[] Preferred = FindPerformanceCores();
    private readonly bool _selected;

    public PerformanceCoreScope()
    {
        if (Preferred.Length == 0 ||
            GetProcessAffinityMask(GetCurrentProcess(), out nuint process, out nuint system) == 0 || process != system ||
            GetThreadSelectedCpuSets(GetCurrentThread(), null, 0, out uint count) == 0 || count != 0 ||
            GetProcessDefaultCpuSets(GetCurrentProcess(), null, 0, out count) == 0 || count != 0)
            return;

        fixed (uint* ids = Preferred)
            _selected = SetThreadSelectedCpuSets(GetCurrentThread(), ids, (uint)Preferred.Length) != 0;
    }

    public void Dispose()
    {
        if (!_selected) return;
        // Preserve a host selection made while the model was running.
        uint* current = stackalloc uint[64];
        if (GetThreadSelectedCpuSets(GetCurrentThread(), current, 64, out uint count) != 0 &&
            (count != Preferred.Length || !new ReadOnlySpan<uint>(current, (int)count).SequenceEqual(Preferred)))
            return;
        SetThreadSelectedCpuSets(GetCurrentThread(), null, 0);
    }

    private static uint[] FindPerformanceCores()
    {
        if (!OperatingSystem.IsWindowsVersionAtLeast(10, 0, 22000)) return [];
        GetSystemCpuSetInformation(null, 0, out uint bytes, GetCurrentProcess(), 0);
        if (bytes is 0 or > 65536) return [];
        var buffer = new byte[bytes];
        fixed (byte* data = buffer)
        {
            if (GetSystemCpuSetInformation(data, bytes, out uint length, GetCurrentProcess(), 0) == 0 ||
                length > bytes) return [];

            var ids = new List<uint>();
            int fastest = -1, slowest = int.MaxValue;
            for (uint offset = 0; offset < length;)
            {
                // SYSTEM_CPU_SET_INFORMATION has a variable size and a tagged union.
                if (length - offset < 8) return [];
                byte* entry = data + offset;
                uint size = *(uint*)entry;
                if (size < 8 || size > length - offset) return [];
                offset += size;
                if (*(uint*)(entry + 4) != 0) continue;
                if (size < 32 || *(ushort*)(entry + 12) != 0) return [];
                // Avoid overriding allocation policies on partitioned hosts.
                if ((entry[19] & 2) != 0) return [];
                int efficiency = entry[18];
                slowest = Math.Min(slowest, efficiency);
                if (efficiency > fastest)
                {
                    fastest = efficiency;
                    ids.Clear();
                }
                if (efficiency == fastest) ids.Add(*(uint*)(entry + 8));
            }
            return fastest > slowest && ids.Count >= Math.Min(4, Environment.ProcessorCount) ? ids.ToArray() : [];
        }
    }

    [DllImport("kernel32.dll")] private static extern nint GetCurrentThread();
    [DllImport("kernel32.dll")] private static extern nint GetCurrentProcess();
    [DllImport("kernel32.dll")] private static extern int GetSystemCpuSetInformation(byte* data, uint size, out uint length, nint process, uint flags);
    [DllImport("kernel32.dll")] private static extern int GetProcessAffinityMask(nint process, out nuint mask, out nuint system);
    [DllImport("kernel32.dll")] private static extern int GetThreadSelectedCpuSets(nint thread, uint* ids, uint size, out uint count);
    [DllImport("kernel32.dll")] private static extern int GetProcessDefaultCpuSets(nint process, uint* ids, uint size, out uint count);
    [DllImport("kernel32.dll")] private static extern int SetThreadSelectedCpuSets(nint thread, uint* ids, uint size);
}
