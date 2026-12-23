using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

bool allowGeneric = args is ["--allow-generic", ..];
if (allowGeneric) args = args[1..];
if (args.Length < 6)
    throw new ArgumentException("Expected [--allow-generic] model-directory output-directory threads repetitions budget-MiB input.f32le.bin ...");

string modelPath = args[0];
string outputPath = args[1];
Directory.CreateDirectory(outputPath);
int threads = int.Parse(args[2], CultureInfo.InvariantCulture);
int repetitions = int.Parse(args[3], CultureInfo.InvariantCulture);
int budgetMiB = int.Parse(args[4], CultureInfo.InvariantCulture);
var budget = new MemoryBudget((long)budgetMiB << 20, 2, threads);
using var scheduler = budget.CpuScheduler;
using var process = Process.GetCurrentProcess();
var inputs = args.Skip(5).Select(path => MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(path)).ToArray()).ToArray();
long allocatedAtLoad = GC.GetTotalAllocatedBytes(true);
long start = Stopwatch.GetTimestamp();
using var model = YoloRuntime.LoadShared(modelPath, budget);
long resident = budget.ReservedBytes;
double load = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
long loadAllocated = GC.GetTotalAllocatedBytes(true) - allocatedAtLoad;
long loadHighWater = budget.HighWaterBytes;
using var session = model.CreateSession();
var engine = GetEngine(session);
var specialized = engine as YoloV8InferenceSession;
if (specialized is null && !allowGeneric)
    throw new InvalidOperationException("Expected the YOLOv8n kernel.");
Console.WriteLine(FormattableString.Invariant($"load_ms={load:F3} load_allocated_bytes={loadAllocated} load_peak_reserved_bytes={loadHighWater} model_bytes={resident} session_bytes={budget.ReservedBytes - resident} peak_bytes={budget.HighWaterBytes}"));
Console.WriteLine($"specialized={specialized is not null} dynamic={RuntimeFeature.IsDynamicCodeSupported} SSE2={Sse2.IsSupported} AVX2={Avx2.IsSupported} FMA={Fma.IsSupported}");
var rows = new List<string> { "iteration,input,wall_ms,cpu_ms,allocated_bytes,working_set" };
string counterUnit = OperatingSystem.IsWindows() ? "thread_cycles" : "thread_cpu_ns";
var layers = new List<string> { $"iteration,input,name,wall_ms,worker_ms,{counterUnit}" };
var hashes = new string[inputs.Length];
for (int i = -3; i < repetitions + (specialized is null ? 0 : 3); i++)
{
    int index = Math.Max(i, 0) % inputs.Length;
    inputs[index].CopyTo(engine.Input);
    bool profile = i >= repetitions;
    if (specialized is not null)
    {
        specialized.ReadThreadCounter = profile ? ThreadClock.Read : null;
        specialized.ObserveLayer = profile ? (name, ticks) => layers.Add(FormattableString.Invariant(
            $"{i},{index},{name},{ticks * 1000.0 / Stopwatch.Frequency:F6},{specialized.ActiveTicks * 1000.0 / Stopwatch.Frequency:F6},{specialized.ThreadCounter}")) : null;
    }
    process.Refresh();
    TimeSpan before = process.TotalProcessorTime;
    long allocated = GC.GetTotalAllocatedBytes(true);
    start = Stopwatch.GetTimestamp();
    engine.Run(default);
    double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    allocated = GC.GetTotalAllocatedBytes(true) - allocated;
    process.Refresh();
    double cpu = (process.TotalProcessorTime - before).TotalMilliseconds;
    var output = MemoryMarshal.AsBytes(engine.Output.Span);
    string hash = Convert.ToHexString(SHA256.HashData(output));
    if (hashes[index] is null)
    {
        hashes[index] = hash;
        using var stream = File.Create(Path.Combine(outputPath, $"{index}.f32le.bin"));
        stream.Write(output);
    }
    if (hashes[index] != hash) throw new InvalidOperationException("Output changed across repetitions.");
    if (profile) continue;
    rows.Add(FormattableString.Invariant($"{i},{index},{elapsed:F6},{cpu:F3},{allocated},{process.WorkingSet64}"));
    Console.WriteLine(rows[^1]);
}
File.WriteAllLines(Path.Combine(outputPath, "iterations.csv"), rows);
if (specialized is not null) File.WriteAllLines(Path.Combine(outputPath, "layers.csv"), layers);
File.WriteAllLines(Path.Combine(outputPath, "hashes.txt"), hashes);

[UnsafeAccessor(UnsafeAccessorKind.Field, Name = "_inference")]
static extern ref IYoloInferenceSession GetEngine(YoloSession session);

internal static class ThreadClock
{
    [DllImport("kernel32.dll", ExactSpelling = true)]
    private static extern int QueryThreadCycleTime(nint handle, out long cycles);

    [StructLayout(LayoutKind.Sequential)]
    private struct TimeSpec
    {
        internal long Seconds;
        internal long Nanoseconds;
    }

    [DllImport("libc", EntryPoint = "clock_gettime", ExactSpelling = true)]
    private static extern int ClockGetTime(int clock, out TimeSpec value);

    internal static long Read()
    {
        if (OperatingSystem.IsWindows() && QueryThreadCycleTime(-2, out long cycles) != 0)
            return cycles;
        if (OperatingSystem.IsLinux() && ClockGetTime(3, out var value) == 0)
            return value.Seconds * 1_000_000_000 + value.Nanoseconds;
        throw new PlatformNotSupportedException("Thread profiling requires a Windows or Linux thread clock.");
    }
}
