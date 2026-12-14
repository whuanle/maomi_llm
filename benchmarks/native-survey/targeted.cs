#:property PublishAot=false
#:property IsAotCompatible=false
#:property PublishTrimmed=false
#:property EnableTrimAnalyzer=false
#:project ../../src/Maomi.LLM.Runtime.Embedding.Bge/Maomi.LLM.Runtime.Embedding.Bge.csproj
#:project ../../src/Maomi.LLM.Runtime.Embedding.E5/Maomi.LLM.Runtime.Embedding.E5.csproj
#:project ../../src/Maomi.LLM.Runtime.Embedding.Gte/Maomi.LLM.Runtime.Embedding.Gte.csproj
#:project ../../src/Maomi.LLM.Runtime.Embedding.MiniLM/Maomi.LLM.Runtime.Embedding.MiniLM.csproj
#:project ../../src/Maomi.LLM.Runtime.Translation.M2M100/Maomi.LLM.Runtime.Translation.M2M100.csproj
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.Models.Embedding.E5;
using Maomi.LLM.Runtime.Models.Embedding.Gte;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Maomi.LLM.Runtime.Models.Embedding.Bge;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

if (!OperatingSystem.IsWindows() || args.Length is < 2 or > 3)
    throw new ArgumentException("Windows: expected model directory and CPU permits (1 or 4), optionally mini or a BERT profile ID.");
string? selected = args.ElementAtOrDefault(2);
int permits = int.Parse(args[1]);
using var proc = Process.GetCurrentProcess();
proc.ProcessorAffinity = permits switch { 1 => 256, 4 => 1360, _ => throw new ArgumentOutOfRangeException() };
[DllImport("kernel32.dll", SetLastError = true)]
static extern bool QueryProcessCycleTime(nint process, out ulong cycles);
ulong Cycles() => QueryProcessCycleTime(proc.Handle, out var n) ? n : throw new System.ComponentModel.Win32Exception();
void Measure<T>(string name, string input, int[] ids, Func<T> run, Func<T, object> output, int count)
{
    var expected = JsonSerializer.Serialize(output(run()));
    var samples = new double[count];
    var cycles = new ulong[count];
    for (int i = -2; i < count; i++)
    {
        ulong before = Cycles();
        long start = Stopwatch.GetTimestamp();
        var result = run();
        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        ulong cost = Cycles() - before;
        if (JsonSerializer.Serialize(output(result)) != expected) throw new InvalidDataException(name);
        if (i < 0) continue;
        samples[i] = ms;
        cycles[i] = cost;
    }
    Console.WriteLine(JsonSerializer.Serialize(new { name, permits, input, ids, samples, cycles, result = JsonSerializer.Deserialize<JsonElement>(expected) }));
}
ModelLoader Loader(ModelAdapter adapter) => new(new() { MaxControlledBytes = 5L << 30, MaxCpuConcurrency = permits },
    adapters: new ModelAdapterRegistry(adapter));
void Verify(ModelLoader loader)
{
    if (loader.CpuScheduler.HighWaterCompute > permits || loader.CpuScheduler.ActiveCompute != 0 ||
        loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0) throw new InvalidOperationException();
}
const string text = "The train from London arrives at noon. The next train leaves for Paris at three in the afternoon.";
if (selected == "mini")
{
    foreach (var format in new[] { "q8_0", "f16", "f32", "safe" })
    {
        var path = format == "safe" ? "artifacts/models/embedding/model.safetensors" :
            Path.Combine(args[0], "minilm-l6-v2", $"minilm-l6-v2-{format}.gguf");
        var loader = Loader(MiniLmEmbeddingRuntime.Adapter);
        using var cpu = loader.CpuScheduler;
        using (var model = loader.Load(path))
        using (var session = model.CreateMiniLmEmbeddingSession())
        {
            foreach (int repeats in new[] { 1, 4 })
            {
                string input = string.Join(' ', Enumerable.Repeat(text, repeats));
                Measure("minilm-" + format, input, [], () => session.Run(input),
                    r => !r.Truncated ? new { count = r.TokenCount, vector = r.Vector.ToArray() } :
                        throw new InvalidDataException(format), 16);
            }
        }
        Verify(loader);
    }
    return;
}
foreach (var definition in E5EmbeddingRuntime.Definitions.Concat(GteEmbeddingRuntime.Definitions).Concat(BgeEmbeddingRuntime.Definitions))
{
    string name = definition.Id, root = Path.Combine(args[0], name);
    if (selected != null && selected != name) continue;
    var loader = Loader(definition.Family switch { "e5" => E5EmbeddingRuntime.Adapter, "gte" => GteEmbeddingRuntime.Adapter, _ => BgeEmbeddingRuntime.Adapter });
    using var cpu = loader.CpuScheduler;
    using var tokenizer = BertWordPieceTokenizer.Create(definition, File.ReadAllBytes(Path.Combine(root, "vocab.txt")));
    using (var model = loader.Load(Path.Combine(root, "model.safetensors")))
    using (var session = definition.Family switch { "e5" => model.CreateE5EmbeddingSession(), "gte" => model.CreateGteEmbeddingSession(), _ => model.CreateBgeEmbeddingSession() })
    {
        foreach (int repeats in new[] { 1, 4 })
        {
            string sentence = name == "bge-small-zh-v1.5" ? "从伦敦开来的列车中午到站，下一班前往巴黎的列车下午三点发车。" : text;
            string input = string.Join(' ', Enumerable.Repeat(sentence, repeats));
            int[] ids = new int[512];
            int n = tokenizer.Encode(input, ids, true, out _);
            Measure(name, input, ids[..n], () => session.Run(input),
                r => r.TokenCount == n && !r.Truncated ? r.Vector.ToArray() : throw new InvalidDataException(name), 16);
        }
    }
    Verify(loader);
    if (selected != null) return;
}
if (selected != null) throw new ArgumentException("Unknown BERT profile: " + selected);
{
    var loader = Loader(M2M100TranslationRuntime.Adapter);
    using var cpu = loader.CpuScheduler;
    using (var model = loader.Load(Path.Combine(args[0], "m2m100-418m","maomi-m2m100-f32","model.safetensors")))
    using (var session = model.CreateM2M100TranslationSession())
    {
        const string source = "Hello, world!";
        Measure("m2m100-418m", source, [], () => session.Run(new(source)), r => new { ids=r.TokenIds.ToArray(), text=r.Text, count=r.SourceTokenCount }, 8);
    }
    Verify(loader);
}
