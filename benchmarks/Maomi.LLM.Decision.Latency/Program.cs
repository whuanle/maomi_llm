using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;
using V4 = Maomi.LLM.Runtime.Models.Jev.JevOS;
using Q4 = Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;
using V5 = Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

if (args.Length != 4)
    throw new ArgumentException("Expected model name, threads (0 for Load defaults), questions.json and weights directory.");
string name = args[0];
int threads = int.Parse(args[1]);
if (name == "lengths")
{
    using var tokenizer = V4.JevOsRuntime.Load(Path.Combine(args[3], "jevos-v4/jevos-v4-q8_0.gguf"));
    var lengths = new Dictionary<string, int?>();
    foreach (string line in File.ReadLines(args[2]))
    {
        var item = JsonSerializer.Deserialize<Item>(line)!;
        string prompt = V4.JevOsSession.BuildPrompt(item.evidence, item.question);
        try
        {
            lengths.Add(item.id, tokenizer.Session.TokenizePrompt(prompt).Length);
        }
        catch (EngineException ex) when (ex.Code == EngineError.InputLimitExceeded)
        {
            lengths.Add(item.id, null);
        }
    }
    Console.WriteLine(JsonSerializer.Serialize(lengths));
    return;
}
var plan = JsonSerializer.Deserialize<Plan>(File.ReadAllText(args[2]))!;
string file = name switch
{
    "v4" => "jevos-v4/jevos-v4-q8_0.gguf",
    "v5" => "jevos-v5/jevos-v5-q8_0.gguf",
    "q4" or "q4-int8" => "jevos-v4/jevos-v4-q4_k_m.gguf",
    "verdict" => "verdict-small/model.safetensors",
    "watt" => "watt-flash-0.1/model.safetensors",
    _ => throw new ArgumentException("Unknown model.")
};
string path = Path.Combine(args[3], file);
string sha256;
using (var stream = File.OpenRead(path))
    sha256 = Convert.ToHexStringLower(SHA256.HashData(stream));
if (name == "v5")
{
    using var model = threads == 0 ? V5.JevOsRuntime.Load(path) :
        ModelHandle<V5.JevOsSession>.Load(path, V5.JevOsRuntime.CreateEngineOptions() with { MaxCpuConcurrency = threads },
            new(V5.JevOsRuntime.Adapter), V5.JevOsRuntime.CreateJevOsSession);
    Measure(row =>
    {
        var answer = model.Session.Run(row.evidence, row.question);
        return (answer.YesProbability, answer.PromptTokens);
    }, prompt => model.Session.TokenizePrompt(prompt), V5.JevOsSession.BuildPrompt);
}
else if (name is "q4" or "q4-int8")
{
    bool int8 = name == "q4-int8";
    using var model = threads == 0
        ? (int8 ? Q4.JevOsRuntime.LoadWithInt8Activations(path) : Q4.JevOsRuntime.Load(path))
        : ModelHandle<Q4.JevOsSession>.Load(path, Q4.JevOsRuntime.CreateEngineOptions() with { MaxCpuConcurrency = threads },
            new(Q4.JevOsRuntime.Adapter), int8 ? Q4.JevOsRuntime.CreateJevOsInt8Session : Q4.JevOsRuntime.CreateJevOsSession);
    Measure(row =>
    {
        var answer = model.Session.Run(row.evidence, row.question);
        return (answer.YesProbability, answer.PromptTokens);
    }, prompt => model.Session.TokenizePrompt(prompt), Q4.JevOsSession.BuildPrompt);
}
else if (name == "v4")
{
    using var model = threads == 0 ? V4.JevOsRuntime.Load(path) :
        ModelHandle<V4.JevOsSession>.Load(path, V4.JevOsRuntime.CreateEngineOptions() with { MaxCpuConcurrency = threads },
            new(V4.JevOsRuntime.Adapter), V4.JevOsRuntime.CreateJevOsSession);
    Measure(row =>
    {
        var answer = model.Session.Run(row.evidence, row.question);
        return (answer.YesProbability, answer.PromptTokens);
    }, prompt => model.Session.TokenizePrompt(prompt), V4.JevOsSession.BuildPrompt);
}
else if (threads == 0)
{
    using var model = name == "watt" ? WattFlashRuntime.Load(path) : VerdictSmallRuntime.Load(path);
    // The convenience facade exposes the answer only.
    Measure(row => (model.Choose(row.evidence, row.question, [new("No"), new("Yes")]).Probabilities[1], null));
}
else
{
    bool watt = name == "watt";
    var options = watt ? WattFlashRuntime.CreateEngineOptions() : VerdictSmallRuntime.CreateEngineOptions();
    var loader = new ModelLoader(options with { MaxCpuConcurrency = threads },
        adapters: new(watt ? WattFlashRuntime.Adapter : VerdictSmallRuntime.Adapter));
    using var cpu = loader.CpuScheduler;
    using var model = loader.Load(path);
    using var session = watt ? model.CreateWattFlashSession() : model.CreateVerdictSmallSession();
    Measure(row =>
    {
        var result = session.Choose(row.evidence, row.question, [new("No"), new("Yes")]);
        return (result.Answers[0].Probabilities[1], result.ComputedTokens);
    });
}

void Measure(Func<Item, (double probability, int? tokens)> run, Func<string, int[]>? tokenize = null,
    Func<string, string, string>? buildPrompt = null)
{
    var records = new List<object>(plan.cases.Length * plan.orders.Length);
    var meta = new List<object>();
    using var process = Process.GetCurrentProcess();
    foreach (var row in plan.warmup) run(row);
    var cpuStart = process.TotalProcessorTime;
    long allocated = GC.GetTotalAllocatedBytes(true);
    for (int round = 0; round < plan.orders.Length; round++)
    {
        foreach (int index in plan.orders[round])
        {
            var row = plan.cases[index];
            long start = Stopwatch.GetTimestamp();
            var (prob, count) = run(row);
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            records.Add(new { row.id, round, ms, prob, count });
        }
    }
    long allocatedBytes = GC.GetTotalAllocatedBytes(true) - allocated;
    double cpuMs = (process.TotalProcessorTime - cpuStart).TotalMilliseconds;
    long peakBytes = process.PeakWorkingSet64;
    if (tokenize != null)
    {
        foreach (var row in plan.warmup.Concat(plan.cases))
        {
            string prompt = buildPrompt!(row.evidence, row.question);
            meta.Add(new { row.id, prompt, tokens = tokenize(prompt) });
        }
    }
    Console.WriteLine(JsonSerializer.Serialize(new { name, threads, file, sha256, records, meta, allocatedBytes, cpuMs, peakBytes }));
}

record Item(string id, string evidence, string question);
record Plan(Item[] cases, Item[] warmup, int[][] orders);
