using System.Buffers.Binary;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;

// Host policy only. Select one available logical processor per physical core.
// Do not install a process-wide policy when a model is loaded by an application.
internal static class CpuAffinity
{
    internal static long Resolve(string value)
    {
        if (long.TryParse(value, out long mask) && mask >= 0) return mask;
        if (value is not ("performance" or "physical" or "efficiency"))
            throw new ArgumentException("Expected a decimal affinity mask, performance, efficiency or physical.");
        if (!OperatingSystem.IsWindows() || !Environment.Is64BitProcess)
            throw new PlatformNotSupportedException("Automatic CPU selection requires 64-bit Windows. Supply a numeric mask.");
        return WindowsMask(value);
    }

    [SupportedOSPlatform("windows")]
    private static long WindowsMask(string policy)
    {
        using var process = Process.GetCurrentProcess();
        long allowed = process.ProcessorAffinity;
        GetSystemCpuSetInformation(null, 0, out uint length, process.Handle, 0);
        if (length == 0) throw new Win32Exception();
        var data = new byte[length];
        if (!GetSystemCpuSetInformation(data, length, out uint used, process.Handle, 0))
            throw new Win32Exception();
        return Select(data.AsSpan(0, checked((int)used)), allowed, policy);
    }

    internal static long Select(ReadOnlySpan<byte> data, long allowed, string policy)
    {
        // SYSTEM_CPU_SET_INFORMATION has a variable record size and a tagged union.
        var cores = new Dictionary<byte, (byte Class, long Bit)>();
        while (!data.IsEmpty)
        {
            if (data.Length < 8) throw new InvalidDataException("Truncated CPU set.");
            int size = BinaryPrimitives.ReadInt32LittleEndian(data);
            if (size < 8 || size > data.Length) throw new InvalidDataException("Invalid CPU set length.");
            var entry = data[..size];
            data = data[size..];
            if (BinaryPrimitives.ReadInt32LittleEndian(entry[4..]) != 0) continue;
            if (entry.Length < 20) throw new InvalidDataException("Truncated CPU record.");
            if (BinaryPrimitives.ReadUInt16LittleEndian(entry[12..]) != 0 || entry[14] >= 64)
                throw new NotSupportedException("Multiple processor groups require explicit host configuration.");
            long bit = 1L << entry[14];
            // Do not use cores allocated exclusively to another process.
            if ((bit & allowed) != 0 && (entry[19] & 6) != 2)
                cores.TryAdd(entry[15], (entry[18], bit));
        }
        if (cores.Count == 0) throw new InvalidOperationException("No allowed CPU.");
        byte target = policy == "efficiency" ? cores.Values.Min(x => x.Class) : cores.Values.Max(x => x.Class);
        long mask = 0;
        foreach (var core in cores.Values)
            if (policy == "physical" || core.Class == target) mask |= core.Bit;
        return mask;
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool GetSystemCpuSetInformation([Out] byte[]? data, uint length, out uint used, nint process, uint flags);
}
