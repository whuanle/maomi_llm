using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

if (!OperatingSystem.IsWindows()) throw new PlatformNotSupportedException("Windows thread counters required.");
using var process = Process.GetCurrentProcess();
process.ProcessorAffinity = int.Parse(args[2]);
using var engine = QingYiTranslationRuntime.LoadWithBudget(args[0], new(256L << 20, 1, 1));
engine.Translate("Good morning, everyone.", "en", "zh");
foreach (string line in File.ReadLines(args[1]))
{
    using var data = JsonDocument.Parse(line);
    string Get(string key) => data.RootElement.GetProperty(key).GetString()!;
    string input = Get("text"), source = Get("source"), target = Get("target");
    Profile.Reset();
    var start = Profile.Now;
    var result = engine.Run(input, source, target);
    Profile.Add("total", start);
    Console.WriteLine(JsonSerializer.Serialize(new
    {
        id = Get("id"), result, Profile.Source, Profile.Ids, Profile.Measures,
        Profile.WeightReads, Profile.OutputWrites, frequency = Stopwatch.Frequency
    }));
}

// Single-threaded Windows diagnostic. CPU time ticks are coarse. Sum over a corpus,
// and use thread cycles to resolve short calls that fall between accounting ticks.
static class Profile
{
    public readonly record struct Stamp(long Wall, long Cpu, ulong Cycles, long Allocated);
    public sealed class Totals
    {
        public int Calls { get; set; }
        public long Wall { get; set; }
        public long Cpu { get; set; }
        public ulong Cycles { get; set; }
        public long Allocated { get; set; }
    }

    [DllImport("kernel32.dll")]
    private static extern bool GetThreadTimes(nint thread, out long created, out long exited, out long kernel, out long user);
    [DllImport("kernel32.dll")]
    private static extern bool QueryThreadCycleTime(nint thread, out ulong cycles);

    internal static Stamp Now
    {
        get
        {
            if (!GetThreadTimes(-2, out _, out _, out long kernel, out long user) ||
                !QueryThreadCycleTime(-2, out ulong cycles))
                throw new InvalidOperationException("Thread accounting unavailable.");
            return new(Stopwatch.GetTimestamp(), user + kernel, cycles, GC.GetAllocatedBytesForCurrentThread());
        }
    }

    internal static readonly Dictionary<string, Totals> Measures = new();
    internal static Stamp DecodeStart = default;
    internal static long WeightReads, OutputWrites;
    internal static int[] Source = [], Ids = [];

    internal static void Reset()
    {
        foreach (var key in Measures.Keys) Measures[key] = new();
        WeightReads = OutputWrites = 0;
    }

    internal static void Add(string name, Stamp start)
    {
        var end = Now;
        if (!Measures.TryGetValue(name, out var total)) Measures[name] = total = new();
        total.Calls++;
        total.Wall += end.Wall - start.Wall;
        total.Cpu += end.Cpu - start.Cpu;
        total.Cycles += end.Cycles - start.Cycles;
        total.Allocated += end.Allocated - start.Allocated;
    }

    internal static string Decode(Tokenizer tokenizer, ReadOnlySpan<int> tokens)
    {
        Ids = tokens.ToArray();
        var start = Now;
        string text = tokenizer.Decode(tokens);
        Add("detokenize", start);
        return text;
    }

    internal readonly struct Timer(string name) : IDisposable
    {
        private readonly Stamp _start = Now;
        public void Dispose() => Add(name, _start);
    }

    internal readonly struct ProjectTimer(int rows, int cols, int width) : IDisposable
    {
        private readonly Stamp _start = Now;
        public void Dispose()
        {
            Add("project", _start);
            WeightReads += (long)width * cols * ((rows + 3) / 4);
            OutputWrites += (long)rows * cols * sizeof(float);
        }
    }
}
