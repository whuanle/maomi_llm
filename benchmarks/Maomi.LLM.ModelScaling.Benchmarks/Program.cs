using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Translation.Marian;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Models.Embedding.E5;
using Maomi.LLM.Runtime.Models.Embedding.Gte;
using Maomi.LLM.Runtime.Models.Embedding.Granite;
using Maomi.LLM.Runtime.Models.Embedding.MpNet;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualE5;
using Maomi.LLM.Runtime.Models.Embedding.MultilingualMiniLM;
using Maomi.LLM.Runtime.Models.Embedding.Nomic;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;
using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Models.Embedding.JevEmbed;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using V4 = Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsRuntime;
using Q4 = Maomi.LLM.Runtime.Models.Jev.JevOS.Q4.JevOsRuntime;
using V5 = Maomi.LLM.Runtime.Models.Jev.JevOS.V5.JevOsRuntime;

bool survey = args is [_, "--survey", ..];
if (args.Length == 0 || (!survey && args.Length > 2)) throw new ArgumentException("Expected models-root [profile | --survey [profiles...]].");
var selected = args.Skip(2).ToHashSet(StringComparer.OrdinalIgnoreCase);
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
const string sentence = "The train arrives at noon.";
string evidence = "The train from London arrives at noon. The next train leaves for Paris at three in the afternoon.";
if (survey && Environment.GetEnvironmentVariable("MAOMI_SURVEY_LONG") == "1")
    evidence = string.Join(' ', Enumerable.Repeat(evidence, 4));
const string question = "Does the train from London arrive at noon?";
bool matched = false;
Console.WriteLine(survey ? NativeSurvey.Header : "profile,order,permits,peak,ms,managed_bytes,output_sha256");
Run("Plamo", "plamo-3-translate-0.8b/maomi-plamo-bf16/reference-v2-contextual-decoder/model.safetensors",
    PlamoTranslationRuntime.Adapter, m => m.CreatePlamoTranslationSession(), s => s.Run(new(sentence)),
    r => Translation(r.TokenIds, r.Text, r.ForcedEos));
Run("IndexTranslate", "index-translate-2b/maomi-indextranslate-bf16/reference-v2-standalone-config/model.safetensors",
    IndexTranslateRuntime.Adapter, m => m.CreateIndexTranslateTranslationSession(), s => s.Run(new(sentence)),
    r => Translation(r.TokenIds, r.Text, r.ForcedEos));
Run("Hunyuan", "hy-mt3-1.8b/maomi-hunyuan-bf16/model.safetensors",
    HunyuanTranslationRuntime.Adapter, m => m.CreateHunyuanTranslationSession(), s => s.Run(new(sentence)),
    r => Translation(r.TokenIds, r.Text, r.ForcedEos));
foreach (var name in new[] { "m2m100-418m", "small100" })
    Run(name, name + "/maomi-m2m100-f32/model.safetensors", M2M100TranslationRuntime.Adapter,
        m => m.CreateM2M100TranslationSession(), s => s.Run(new("Hello, world!")),
        r => Translation(r.TokenIds, r.Text, r.ForcedEos));
foreach (var (name, adapter) in new[] { ("jevembed-kalm-mini", JevEmbedRuntime.Qwen2Adapter),
    ("jevembed-qwen3-0.6b", JevEmbedRuntime.Qwen3Adapter) })
    Run(name, name + "/maomi/jevembed-f32.gguf", adapter, m => m.CreateJevEmbedSession(), s => s.Run(evidence),
        r => $"{r.TokenCount} {r.Truncated} {Convert.ToHexString(MemoryMarshal.AsBytes(r.Vector.ToArray().AsSpan()))}");
Run("jevos-v4", "jevos-v4/jevos-v4-q8_0.gguf", V4.Adapter,
    m => V4.CreateJevOsSession(m), s => s.Run(evidence, question),
    r => Decision(r.NoLogit, r.YesLogit, r.YesProbability, r.PromptTokens));
// The default inventory already covers Q4 through the extra-format probe.
if (selected.Contains("jevos-v4-q4") || (!survey && args.Length == 2))
    Run("jevos-v4-q4", "jevos-v4/jevos-v4-q4_k_m.gguf", Q4.Adapter,
        m => Q4.CreateJevOsSession(m), s => s.Run(evidence, question),
        r => Decision(r.NoLogit, r.YesLogit, r.YesProbability, r.PromptTokens));
Run("jevos-v5", "jevos-v5/jevos-v5-q8_0.gguf", V5.Adapter,
    m => V5.CreateJevOsSession(m), s => s.Run(evidence, question),
    r => Decision(r.NoLogit, r.YesLogit, r.YesProbability, r.PromptTokens));
if (survey)
{
    // Explicit opt-in probes, excluded from the default inventory.
    if (selected.Contains("Plamo-reuse"))
        Run("Plamo-reuse", "plamo-3-translate-0.8b/maomi-plamo-bf16/reference-v2-contextual-decoder/model.safetensors",
            PlamoTranslationRuntime.Adapter, m => m.CreatePlamoTranslationSession(new() { RetainedKvBlocks = 3 }),
            s => s.Run(new(sentence)), r => Translation(r.TokenIds, r.Text, r.ForcedEos));
    foreach (var name in new[] { "m2m100-418m", "small100" })
        if (selected.Contains(name + "-reuse"))
            Run(name + "-reuse", name + "/maomi-m2m100-f32/model.safetensors", M2M100TranslationRuntime.Adapter,
                m => m.CreateM2M100TranslationSession(new() { RetainedKvBlocks = 1 }), s => s.Run(new("Hello, world!")),
                r => Translation(r.TokenIds, r.Text, r.ForcedEos));
    if (selected.Contains("IndexTranslate-pool4"))
        Run("IndexTranslate-pool4", "index-translate-2b/maomi-indextranslate-bf16/reference-v2-standalone-config/model.safetensors",
            IndexTranslateRuntime.Adapter, m => m.CreateIndexTranslateTranslationSession(new() { ReuseLinearState = true, RetainedKvBlocks = 3, MaxRetainedLinearStates = 4 }),
            s => s.Run(new(sentence)), r => Translation(r.TokenIds, r.Text, r.ForcedEos));
    if (selected.Contains("IndexTranslate-reuse"))
        Run("IndexTranslate-reuse", "index-translate-2b/maomi-indextranslate-bf16/reference-v2-standalone-config/model.safetensors",
            IndexTranslateRuntime.Adapter, m => m.CreateIndexTranslateTranslationSession(new() { ReuseLinearState = true, RetainedKvBlocks = 3 }),
            s => s.Run(new(sentence)), r => Translation(r.TokenIds, r.Text, r.ForcedEos));
    if (selected.Contains("Hunyuan-reuse"))
        Run("Hunyuan-reuse", "hy-mt3-1.8b/maomi-hunyuan-bf16/model.safetensors",
            HunyuanTranslationRuntime.Adapter, m => m.CreateHunyuanTranslationSession(new() { RetainedKvBlocks = 3 }),
            s => s.Run(new(sentence)), r => Translation(r.TokenIds, r.Text, r.ForcedEos));
    foreach (var precision in new[] { "q8_0", "f16", "f32" })
    {
        if (selected.Contains("marian-" + precision + "-reuse"))
            Run("marian-" + precision + "-reuse", $"opus-mt-en-zh/gguf/maomi-marian-en-zh-{precision}.gguf",
                MarianTranslationRuntime.Adapter, m => m.CreateMarianTranslationSession(new() { RetainedKvBlocks = 1 }),
                s => s.Run("Hello, world!"), r => Translation(r.TokenIds, r.Text, r.ForcedEos));
        Run("marian-" + precision, $"opus-mt-en-zh/gguf/maomi-marian-en-zh-{precision}.gguf",
            MarianTranslationRuntime.Adapter, m => m.CreateMarianTranslationSession(), s => s.Run("Hello, world!"),
            r => Translation(r.TokenIds, r.Text, r.ForcedEos));
        Embed("minilm-" + precision, MiniLmEmbeddingRuntime.Adapter, m => m.CreateMiniLmEmbeddingSession(),
            $"minilm-l6-v2/minilm-l6-v2-{precision}.gguf");
    }
    Embed("minilm-safe", MiniLmEmbeddingRuntime.Adapter, m => m.CreateMiniLmEmbeddingSession(),
        Path.GetFullPath("artifacts/models/embedding/model.safetensors"));
    foreach (var lang in new[] { "en", "zh" })
        Embed($"bge-small-{lang}-v1.5", BgeEmbeddingRuntime.Adapter, m => m.CreateBgeEmbeddingSession());
    Embed("e5-small-v2", E5EmbeddingRuntime.Adapter, m => m.CreateE5EmbeddingSession());
    Embed("gte-small", GteEmbeddingRuntime.Adapter, m => m.CreateGteEmbeddingSession());
    Embed("granite-embedding-small-english-r2", GraniteEmbeddingRuntime.Adapter, m => m.CreateGraniteEmbeddingSession());
    Embed("all-mpnet-base-v2", MpNetEmbeddingRuntime.Adapter, m => m.CreateMpNetEmbeddingSession());
    Embed("multilingual-e5-small", MultilingualE5EmbeddingRuntime.Adapter, m => m.CreateMultilingualE5EmbeddingSession());
    Embed("paraphrase-multilingual-MiniLM-L12-v2", MultilingualMiniLMEmbeddingRuntime.Adapter, m => m.CreateMultilingualMiniLMEmbeddingSession());
    Embed("nomic-embed-text-v1.5", NomicEmbeddingRuntime.Adapter, m => m.CreateNomicEmbeddingSession());
}
if (survey || args.Length == 2)
{
    var request = DecisionRequest.Choose(evidence, question, [new("No"), new("Yes")]);
    foreach (var name in new[] { "verdict-small", "watt-flash-0.1" })
    foreach (var format in new[] { "gguf", "safe" })
    {
        bool watt = name.StartsWith("watt", StringComparison.Ordinal);
        Run(name + "-" + format, name + "/" + (format == "gguf" ? name + "-maomi-f32.gguf" : "model.safetensors"),
            watt ? WattFlashRuntime.Adapter : VerdictSmallRuntime.Adapter,
            m => watt ? m.CreateWattFlashSession() : m.CreateVerdictSmallSession(), s => s.Run(request),
            r => $"{r.ComputedTokens} {r.Answers[0].Label} {string.Join(' ', r.Answers[0].Logits)} {string.Join(' ', r.Answers[0].Probabilities)}");
    }
}
if (survey)
{
    var features = new sbyte[16];
    Run("jev-event", "maomi-jev-reference/maomi-jev-reference.gguf", JevRuntime.Adapter, m => m.CreateJevSession(),
        s => { s.Reset(); return s.Run(features, "hello-This-Is-a-Generic-FileName-000123.txt"); },
        r => $"{string.Join(' ', r.Logits)}|{string.Join(' ', r.Scores)}|{string.Join(' ', r.NextState)}");
    if (selected.Count != 0) throw new ArgumentException(string.Join(", ", selected));
}
if (!matched) throw new ArgumentException("Unknown profile.");

void Embed(string name, ModelAdapter adapter, Func<LoadedModel, IEmbeddingSession> create, string? file = null) =>
    Run(name, file ?? name + "/model.safetensors", adapter, create, s => s.Run(evidence),
        r => $"{r.TokenCount} {r.Truncated} {Convert.ToHexString(MemoryMarshal.AsBytes(r.Vector.ToArray().AsSpan()))}");

static string Translation(IReadOnlyList<int> ids, string text, bool forced) => $"{string.Join(' ', ids)}|{forced}|{text}";
static string Decision(float no, float yes, double p, int tokens) =>
    $"{BitConverter.SingleToInt32Bits(no)} {BitConverter.SingleToInt32Bits(yes)} {BitConverter.DoubleToInt64Bits(p)} {tokens}";

void Run<TSession, TResult>(string name, string path, ModelAdapter adapter, Func<LoadedModel, TSession> create,
    Func<TSession, TResult> infer, Func<TResult, string> inspect) where TSession : IDisposable
{
    if (survey)
    {
        if (args.Length > 2 && !selected.Remove(name)) return;
        matched = true;
        NativeSurvey.Measure(name, Path.Combine(args[0], path), adapter, create, infer, inspect);
        return;
    }
    if (args.Length == 2 && !name.Equals(args[1], StringComparison.OrdinalIgnoreCase)) return;
    matched = true;
    EngineOptions defaults = adapter == WattFlashRuntime.Adapter ? WattFlashRuntime.CreateEngineOptions() : new();
    ModelLoader Loader(int permits) => new(defaults with
    {
        MaxControlledBytes = 7L << 30, MaxCpuConcurrency = permits,
        GgufReadLimits = new() { MaxMetadataBytes = 128L << 20 }
    }, adapters: new ModelAdapterRegistry(adapter));
    var single = Loader(1);
    var multi = Loader(4);
    using var a = single.CpuScheduler;
    using var b = multi.CpuScheduler;
    string file = Path.Combine(args[0], path);
    using (var first = single.Load(file))
    using (var second = multi.Load(file))
    using (var serial = create(first))
    using (var parallel = create(second))
    {
        var reference = inspect(infer(serial));
        if (inspect(infer(parallel)) != reference) throw new InvalidDataException(name + " warmup mismatch.");
        var hash = Convert.ToHexString(SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(reference)));
        int order = 0;
        foreach (char version in "ABBABAAB")
        {
            var scheduler = version == 'A' ? a : b;
            var session = version == 'A' ? serial : parallel;
            long before = GC.GetTotalAllocatedBytes(true);
            long start = Stopwatch.GetTimestamp();
            var result = infer(session);
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            long bytes = GC.GetTotalAllocatedBytes(true) - before;
            if (inspect(result) != reference) throw new InvalidDataException(name + " output mismatch.");
            Console.WriteLine($"{name},{++order},{scheduler.MaxConcurrency},{scheduler.HighWaterCompute},{ms:F3},{bytes},{hash}");
        }
    }
    foreach (var loader in new[] { single, multi })
    {
        var scheduler = loader.CpuScheduler;
        if (scheduler.HighWaterCompute > scheduler.MaxConcurrency || scheduler.ActiveCompute != 0 ||
            scheduler.QueuedOperations != 0 || loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
            throw new InvalidOperationException(name + " CPU limit exceeded or resources outstanding.");
    }
}
