using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;

namespace Maomi.LLM.CoreSoak;

internal sealed class SoakTelemetry(string output) : IDisposable
{
    private readonly FileStream _stream = new(output, FileMode.CreateNew, FileAccess.Write, FileShare.Read);
    internal void Sample(string kind, Stopwatch timer, int requested, SoakProtocol protocol, int minute = 0, Exception? failure = null)
    {
        using Process process = Process.GetCurrentProcess(); process.Refresh();
        using MemoryStream buffer = new();
        using (Utf8JsonWriter json = new(buffer))
        {
            json.WriteStartObject();
            json.WriteString("event", kind); json.WriteString("utc", DateTimeOffset.UtcNow); json.WriteNumber("elapsed_seconds", timer.Elapsed.TotalSeconds); json.WriteNumber("minute", minute); json.WriteNumber("requested_seconds", requested);
            json.WriteNumber("cycles", protocol.Cycles); json.WriteNumber("zero_checks", protocol.ZeroChecks);
            json.WriteNumber("reserved_bytes", protocol.Budget.ReservedBytes); json.WriteNumber("active_sessions", protocol.Budget.ActiveSessions); json.WriteNumber("controlled_high_water", protocol.Budget.HighWaterBytes);
            var cpu = protocol.Budget.CpuScheduler;
            json.WriteNumber("active_compute", cpu.ActiveCompute); json.WriteNumber("queued_operations", cpu.QueuedOperations); json.WriteNumber("parallel_operations", cpu.ParallelOperations); json.WriteNumber("compute_high_water", cpu.HighWaterCompute);
            json.WriteNumber("builds", protocol.Builds); json.WriteNumber("constants_disposed", protocol.DisposedProducts);
            json.WriteNumber("pre_admission_cancels", protocol.PreAdmissionCancels); json.WriteNumber("queued_cancels", protocol.QueuedCancels); json.WriteNumber("queue_full_rejections", protocol.QueueFullRejections); json.WriteNumber("malformed_inspects", protocol.MalformedInspects); json.WriteNumber("malformed_loads", protocol.MalformedLoads);
            json.WriteNumber("allocated_bytes", GC.GetTotalAllocatedBytes()); json.WriteNumber("managed_heap_bytes", GC.GetTotalMemory(false));
            json.WriteStartArray("gc_collections"); for (int i = 0; i <= GC.MaxGeneration; i++) json.WriteNumberValue(GC.CollectionCount(i)); json.WriteEndArray();
            json.WriteNumber("working_set", process.WorkingSet64); json.WriteNumber("peak_working_set", process.PeakWorkingSet64); json.WriteNumber("private_bytes", process.PrivateMemorySize64); json.WriteNumber("threads", process.Threads.Count);
            if (OperatingSystem.IsWindows()) json.WriteNumber("handles", process.HandleCount);
            else json.WriteNumber("fds", Directory.EnumerateFileSystemEntries("/proc/self/fd").Count());
            json.WriteNumber("pid", Environment.ProcessId); json.WriteString("os", RuntimeInformation.OSDescription); json.WriteString("runtime", RuntimeInformation.FrameworkDescription); json.WriteBoolean("dynamic_code", RuntimeFeature.IsDynamicCodeSupported);
            json.WriteBoolean("sse2", Sse2.IsSupported); json.WriteBoolean("sse41", Sse41.IsSupported); json.WriteBoolean("avx2", Avx2.IsSupported); json.WriteBoolean("fma", Fma.IsSupported); json.WriteString("kernel_mode", "Scalar");
            json.WriteNumber("controlled_capacity", SoakProtocol.Options.MaxControlledBytes); json.WriteNumber("max_cpu_concurrency", 1); json.WriteNumber("max_queued_compute", 2); json.WriteNumber("max_sessions", 4);
            json.WriteBoolean("qualified_duration", requested == 3600 && timer.Elapsed.TotalSeconds >= 3600 && protocol.Cycles >= 100 && failure is null && kind == "final");
            if (failure is not null) { json.WriteString("failure_type", failure.GetType().FullName); json.WriteString("failure", failure.ToString()); }
            json.WriteEndObject();
        }
        buffer.Position = 0; buffer.CopyTo(_stream); _stream.WriteByte(10); _stream.Flush(true);
        Console.WriteLine($"{kind} elapsed={timer.Elapsed.TotalSeconds:F3} cycles={protocol.Cycles} reserved={protocol.Budget.ReservedBytes} sessions={protocol.Budget.ActiveSessions}");
    }
    public void Dispose() => _stream.Dispose();
}
