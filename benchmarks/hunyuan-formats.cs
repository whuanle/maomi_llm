#:property PublishAot=false
#:property IsAotCompatible=false
#:property PublishTrimmed=false
#:property EnableTrimAnalyzer=false
#:project ../src/Maomi.LLM.Runtime.Translation.Hunyuan/Maomi.LLM.Runtime.Translation.Hunyuan.csproj
#:project ../src/Maomi.LLM.Runtime.Translation.Plamo/Maomi.LLM.Runtime.Translation.Plamo.csproj
#:project ../src/Maomi.LLM.Runtime.Translation.IndexTranslate/Maomi.LLM.Runtime.Translation.IndexTranslate.csproj
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
#if PLAMO
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using Family = Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoTranslationRuntime;
using Options = Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoTranslationSessionOptions;
using TranslationResult = Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoTranslationResult;
const string prefix = "plamo-3-translate-0.8b", profile = prefix;
#elif INDEX_TRANSLATE
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Family = Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateRuntime;
using Options = Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateTranslationSessionOptions;
using TranslationResult = Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateTranslationResult;
const string prefix = "index-translate-2b-text", profile = prefix + "-bf16";
#else
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Family = Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanTranslationRuntime;
using Options = Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanTranslationSessionOptions;
using TranslationResult = Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanTranslationResult;
const string prefix = "hy-mt3-1.8b", profile = prefix;
#endif

bool scaling = args is ["--q8-scaling", _, _];
bool mixedOnly = args is ["--mixed-only", _, ..];
string? mixed = args is ["--mixed" or "--mixed-only", var path, ..] ? path : null;
if (mixed != null) args = args[2..];
if (!scaling && (args.Length is not (5 or 6) || mixedOnly && args.Length != 6))
    throw new ArgumentException("Expected --q8-scaling q8_0 rounds or [--mixed|--mixed-only q4_k_m] bf16 q8_0 q4_k permits rounds [evaluation-corpus.jsonl].");
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
int permits = scaling ? 6 : int.Parse(args[3]), rounds = int.Parse(scaling ? args[2] : args[4]);
ArgumentOutOfRangeException.ThrowIfLessThan(rounds, 1);
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
string[] names = ["BF16", "Q8_0", "Q4_K", "Q4_K_M"];
var loader = new ModelLoader(new() { MaxControlledBytes = 14L << 30, MaxCpuConcurrency = permits },
    adapters: new ModelAdapterRegistry(Family.Adapter));
using var cpu = loader.CpuScheduler;
using (var bf16 = scaling ? null : loader.Load(args[0]))
using (var q8 = loader.Load(args[1]))
using (var q4 = scaling ? null : loader.Load(args[2]))
using (var q4m = mixed == null ? null : loader.Load(mixed))
{
    LoadedModel[] models = scaling ? [q8, q8, q8, q8] : q4m == null ? [bf16!, q8, q4!] : [bf16!, q8, q4!, q4m];
    int[] threadLimits = [1, 2, 4, 6];
    string[] profiles = [profile, prefix + "-q8_0", prefix + "-q4_k", prefix + "-q4_k_m"];
    for (int i = 0; i < models.Length; i++)
        if (models[i].Descriptor.ValidatedProfile?.ProfileName != profiles[scaling ? 1 : i]) throw new InvalidDataException(names[i]);
    var samples = new List<(string id, string source)>();
    bool quality = args.Length == 6;
    if (quality)
    {
        foreach (var line in File.ReadLines(args[5]).Take(rounds))
        {
            using var record = JsonDocument.Parse(line);
            samples.Add((record.RootElement.GetProperty("id").GetString()!, record.RootElement.GetProperty("source").GetString()!));
        }
        if (samples.Count != rounds) throw new InvalidDataException("Insufficient corpus.");
    }
    else
    {
        if (!scaling) samples.Add(("short", "The train arrives at noon."));
        samples.Add(("fixed", "The morning train was delayed by heavy snow. Passengers who missed their connection can exchange their tickets at the station or take the next bus to the airport at no extra cost."));
    }
    int[][] orders = mixedOnly ? [[3]] : mixed != null || scaling
        ? [[0,1,3,2],[1,2,0,3],[2,3,1,0],[3,0,2,1]]
        : [[0,1,2],[2,1,0],[1,2,0],[0,2,1],[2,0,1],[1,0,2]];
    foreach (var (id, source) in samples)
    {
        Options OptionsFor(int i) => new()
        {
            MaxNewTokens = id == "fixed" ? 16 : 160,
            MaxProjectionThreads = scaling ? threadLimits[i] : 4
        };
        var runtime = models.Select(m => m.CreateInferenceRuntime(new() { WorkerCount = 1, MaxOperationStateBytes = 105L << 20, StreamBufferCapacity = 192 })).ToArray();
        try
        {
#if PLAMO
            var sessions = models.Select((m,i) => runtime[i].CreatePlamoTranslationSession(m, OptionsFor(i))).ToArray();
#elif INDEX_TRANSLATE
            var sessions = models.Select((m,i) => runtime[i].CreateIndexTranslateTranslationSession(m, OptionsFor(i))).ToArray();
#else
            var sessions = models.Select((m,i) => runtime[i].CreateHunyuanTranslationSession(m, OptionsFor(i))).ToArray();
#endif
            var first = new TranslationResult?[models.Length];
            int[]? prompt = null;
            for (int r = quality ? 1 : 0; r <= (quality ? 1 : rounds); r++)
            foreach (int i in orders[(r + orders.Length - 1) % orders.Length])
            {
                var stream = new List<int>();
                double firstMs = 0;
                long start = Stopwatch.GetTimestamp();
                var task = sessions[i].Submit(new(source), new InferenceSubmissionOptions { Streaming = true });
                await foreach (var ev in task.Events)
                {
                    if (ev.IsTerminal) continue;
                    if (stream.Count == 0) firstMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                    stream.Add(int.Parse(ev.Delta!));
                }
                var response = await task.Completion;
                double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                var result = response.Output ?? throw new InvalidDataException(response.Error?.Message);
                var reference = first[scaling ? 0 : i] ??= result;
                prompt ??= result.TokenIds.Take(result.InputTokenCount).ToArray();
                if (!prompt.SequenceEqual(result.TokenIds.Take(result.InputTokenCount)) ||
                    !result.GeneratedTokenIds.SequenceEqual(stream) || !reference.TokenIds.SequenceEqual(result.TokenIds) ||
                    reference.Text != result.Text || cpu.HighWaterCompute > permits ||
                    (id == "fixed" && (!result.ForcedEos || result.GeneratedTokenCount != 16)))
                    throw new InvalidDataException($"Mismatch {id}/{names[i]}");
                if (r > 0) Console.WriteLine(JsonSerializer.Serialize(new { id, format = names[scaling ? 1 : i], permits, projectionThreads = scaling ? threadLimits[i] : 4, round = r,
                    ms, firstMs, decodeMs = ms - firstMs, input = result.InputTokenCount, generated = result.GeneratedTokenCount,
                    forced = result.ForcedEos, text = result.Text, ids = result.GeneratedTokenIds.ToArray(), peak = cpu.HighWaterCompute }));
            }
            foreach (var s in sessions) await s.DisposeAsync();
        }
        finally { foreach (var rt in runtime) await rt.DisposeAsync(); }
    }
}
if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || cpu.ActiveCompute != 0)
    throw new InvalidDataException("Outstanding resources.");
