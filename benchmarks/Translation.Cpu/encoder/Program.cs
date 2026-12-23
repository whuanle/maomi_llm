using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Marian;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

if (args.Length < 7)
    throw new ArgumentException("models-root output.jsonl mask threads clients rounds layout[,layout...] [input.tsv]");
using var process = Process.GetCurrentProcess();
var mask = int.Parse(args[2]);
if (OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) process.ProcessorAffinity = mask;
var threads = int.Parse(args[3]);
var clients = int.Parse(args[4]);
var rounds = int.Parse(args[5]);
var samples = File.ReadAllLines(args.Length > 7 ? args[7] : "benchmarks/Translation.Cpu/encoder/probe.tsv")
    .Select(line => line.Split('\t')).ToArray();
using var writer = new StreamWriter(args[1]) { AutoFlush = true };
void Log(object record) => writer.WriteLine(JsonSerializer.Serialize(record));
foreach (var layout in args[6].Split(','))
{
    bool marian = layout is "f32" or "f16" or "q8_0";
    string path = Path.Combine(args[0], layout switch
    {
        "small100-raw" => "small100/model.safetensors",
        "small100" or "m2m100-418m" => $"{layout}/maomi-m2m100-f32/model.safetensors",
        _ => $"opus-mt-en-zh/gguf/maomi-marian-en-zh-{layout}.gguf"
    });
#if ORIGINAL_ENCODER
    const bool compact = false;
    var adapter = marian ? MarianTranslationRuntime.Adapter : M2M100TranslationRuntime.Adapter;
#else
    bool compact = Environment.GetEnvironmentVariable("ENCODER_PACKED") == "1";
    var adapter = marian ? (compact ? MarianTranslationRuntime.PackedAdapter : MarianTranslationRuntime.Adapter) :
        compact ? M2M100TranslationRuntime.PackedAdapter : M2M100TranslationRuntime.Adapter;
#endif
    var loader = new ModelLoader(new() { MaxControlledBytes = 4L << 30, MaxCpuConcurrency = threads },
        adapters: new ModelAdapterRegistry(adapter));
    var budget = loader.Budget;
    long start = Stopwatch.GetTimestamp();
    using (var model = loader.Load(path))
    {
        var loadMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        var assembly = adapter.GetType().Assembly;
        Log(new { kind = "load", layout, path, loadMs, mask, clients, threads, compact,
            kernel = model.Kernels.Mode.ToString(), fma = model.Kernels.UsesFma,
            framework = RuntimeInformation.FrameworkDescription, os = RuntimeInformation.OSDescription,
            binary = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(assembly.Location))),
            budget.ReservedBytes, process.WorkingSet64 });
        using var sessions = new Sessions(model, clients, marian);
        var inputs = samples.Where(s => !marian || (s[1] == "en" && s[2] == "zh")).ToArray();
        for (int round = 0; round <= rounds; round++)
        {
            var random = new Random(20261223 + round);
            var requests = round == 0 ? inputs[..1] : inputs[1..].OrderBy(_ => random.Next()).ToArray();
            var records = new Result[requests.Length];
            var cpu = process.TotalProcessorTime;
            var allocated = GC.GetTotalAllocatedBytes(true);
            start = Stopwatch.GetTimestamp();
            int cursor = -1;
            void Run(int client)
            {
                int index;
                while ((index = Interlocked.Increment(ref cursor)) < requests.Length)
                    records[index] = sessions.Translate(client, requests[index]);
            }
            if (clients == 1) Run(0);
            else await Task.WhenAll(Enumerable.Range(0, clients).Select(client => Task.Run(() => Run(client))));
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            allocated = GC.GetTotalAllocatedBytes(true) - allocated;
            double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
            process.Refresh();
            for (int i = 0; i < requests.Length; i++)
                Log(new { kind = "request", layout, round, index = i, id = requests[i][0], result = records[i] });
            int complete = records.Count(r => !r.Limit && !string.IsNullOrWhiteSpace(r.Text));
            Log(new { kind = "round", layout, round, ms, cpuMs, allocated, complete, count = requests.Length,
                tokens = records.Sum(r => r.Ids.Count - 1), process.WorkingSet64, process.PeakWorkingSet64, budget.HighWaterBytes });
            Console.WriteLine($"{layout} {round} {ms:F1} ms {complete}/{requests.Length} {cpuMs:F1} CPU ms");
        }
    }
    if (budget.ReservedBytes != 0 || budget.ActiveSessions != 0 ||
        budget.CpuScheduler.ActiveCompute != 0 || budget.CpuScheduler.QueuedOperations != 0)
        throw new InvalidOperationException("Outstanding inference resources.");
    Log(new { kind = "released", layout, budget.ReservedBytes, budget.ActiveSessions });
    budget.CpuScheduler.Dispose();
}

sealed record Result(string Text, IReadOnlyList<int> Ids, int SourceTokens, bool Limit, double Ms);

sealed class Sessions : IDisposable
{
    private readonly IDisposable[] sessions;
    public Sessions(LoadedModel model, int clients, bool marian)
    {
        sessions = new IDisposable[clients];
        for (int i = 0; i < clients; i++)
            sessions[i] = marian ? model.CreateMarianTranslationSession() : model.CreateM2M100TranslationSession();
    }

    internal Result Translate(int index, string[] sample)
    {
        var start = Stopwatch.GetTimestamp();
        if (sessions[index] is MarianTranslationSession marian)
        {
            var result = marian.Run(sample[3]);
            return new(result.Text, result.TokenIds, result.SourceTokenCount, result.ReachedTokenLimit,
                Stopwatch.GetElapsedTime(start).TotalMilliseconds);
        }
        var multilingual = (M2M100TranslationSession)sessions[index];
        var value = multilingual.Run(new(sample[3], sample[1], sample[2]));
        return new(value.Text, value.TokenIds, value.SourceTokenCount, value.ReachedTokenLimit,
            Stopwatch.GetElapsedTime(start).TotalMilliseconds);
    }

    public void Dispose()
    {
        foreach (var session in sessions) session.Dispose();
    }
}
