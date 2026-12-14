using System.Diagnostics;
using System.Globalization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.BM25;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using Maomi.LLM.Runtime.Models.Translation.Marian;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args is ["search"])
{
    Search();
    return;
}
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
if (args is ["bf16", var modelRoot, var scenario, var repetitions])
{
    await Bf16Benchmarks.Run(modelRoot, scenario, int.Parse(repetitions));
    return;
}
if (args is ["marian", var root])
{
    MarianBenchmarks.Run(root);
    return;
}
if (args.Length < 2 || args[0] != "translation")
    throw new ArgumentException("Expected search, bf16 <model-root> <sentence|long> <samples>, marian <model-root> or translation <model-root> [profile ...].");
Console.WriteLine($".NET {Environment.Version} | 1 warmup + 3 samples");
const string text = "Hello, world!";
var selected = args.Skip(2).ToHashSet(StringComparer.Ordinal);
foreach (var precision in new[] { "f32", "f16", "q8_0" })
    Run("marian-" + precision, $"opus-mt-en-zh/gguf/maomi-marian-en-zh-{precision}.gguf",
        MarianTranslationRuntime.Adapter, (model, file) =>
        {
            using var session = model.CreateMarianTranslationSession(new() { MaxNewTokens = 12 });
            Measure(file, () => session.Run(text).TokenIds);
        });
foreach (var family in new[] { "m2m100-418m", "small100" })
    Run(family, $"{family}/maomi-m2m100-f32/model.safetensors", M2M100TranslationRuntime.Adapter, (model, file) =>
    {
        using var session = model.CreateM2M100TranslationSession(new() { MaxNewTokens = 12 });
        Measure(file, () => session.Run(new(text)).TokenIds);
    });
Run("hy-mt3", "hy-mt3-1.8b/maomi-hunyuan-bf16/model.safetensors", HunyuanTranslationRuntime.Adapter, (model, file) =>
{
    using var session = model.CreateHunyuanTranslationSession(new() { MaxNewTokens = 3 });
    Measure(file, () => session.Run(new(text)).TokenIds);
});
Run("plamo", "plamo-3-translate-0.8b/maomi-plamo-bf16/reference-v2-contextual-decoder/model.safetensors",
    PlamoTranslationRuntime.Adapter, (model, file) =>
    {
        using var session = model.CreatePlamoTranslationSession(new() { MaxNewTokens = 3 });
        Measure(file, () => session.Run(new(text)).TokenIds);
    });
Run("index", "index-translate-2b/maomi-indextranslate-bf16/reference-v2-standalone-config/model.safetensors",
    IndexTranslateRuntime.Adapter, (model, file) =>
    {
        using var session = model.CreateIndexTranslateTranslationSession(new() { MaxNewTokens = 3 });
        Measure(file, () => session.Run(new(text)).TokenIds);
    });
if (selected.Count != 0) throw new ArgumentException($"Unknown profiles: {string.Join(", ", selected)}");

void Run(string profile, string file, ModelAdapter adapter, Action<LoadedModel, string> benchmark)
{
    if (args.Length > 2 && !selected.Remove(profile)) return;
    var loader = new ModelLoader(new() { MaxControlledBytes = 7L << 30 }, adapters: new ModelAdapterRegistry(adapter));
    using var scheduler = loader.CpuScheduler;
    using (var model = loader.Load(Path.Combine(args[1], file))) benchmark(model, file);
    if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
        throw new InvalidOperationException($"Resources retained by {profile}.");
}

static void Measure(string file, Func<IReadOnlyList<int>> operation)
{
    int[] ids = operation().ToArray();
    var samples = new double[3];
    for (int i = 0; i < samples.Length; i++)
    {
        long start = Stopwatch.GetTimestamp();
        var result = operation();
        samples[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (!result.SequenceEqual(ids)) throw new InvalidDataException(file);
    }
    Console.WriteLine($"{file} ms={string.Join(",", samples.Select(x => x.ToString("F3")))} median={samples.Order().ElementAt(1):F3} ids={string.Join(",", ids)}");
}

static void Search()
{
    Console.WriteLine("case\tus\tallocated\tchecksum");
    var loader = new ModelLoader(new(), adapters: new ModelAdapterRegistry(JevRuntime.Adapter));
    using (loader.CpuScheduler)
    using (var model = loader.Load("tests/fixtures/jev/maomi-jev-reference.gguf"))
    using (var session = model.CreateJevSession())
    {
        var features = new sbyte[16];
        Repeat("jev", 40000, i =>
        {
            features[0] = (sbyte)i;
            return session.Run(features, "hello-This-Is-a-Generic-FileName-000123.txt").Logits[0];
        });
    }
    var index = new Bm25Index();
    for (int i = 0; i < 10000; i++)
        index.AddText(i.ToString("D6"), "shared word " + (i % 9 == 0 ? "alpha " : "") + "delta " + i);
    foreach (string term in new[] { "shared", "shared alpha", "alpha" })
        Repeat(term, 60, _ => index.Search(term).Sum(h => h.Score + int.Parse(h.DocumentId)));
}

static void Repeat(string name, int count, Func<int, double> operation)
{
    for (int round = 0; round <= 5; round++)
    {
        double sum = 0;
        long allocation = GC.GetAllocatedBytesForCurrentThread(), start = Stopwatch.GetTimestamp();
        for (int i = 0; i < count; i++) sum += operation(i);
        double us = Stopwatch.GetElapsedTime(start).TotalMicroseconds / count;
        long bytes = (GC.GetAllocatedBytesForCurrentThread() - allocation) / count;
        if (round != 0) Console.WriteLine($"{name}\t{us:F4}\t{bytes}\t{sum:R}");
    }
}
