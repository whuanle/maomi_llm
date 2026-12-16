using System.Diagnostics;
using System.Text.Json;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Models;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;
using Maomi.LLM.Runtime.Models.Jev;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Models.Ocr.Oxr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using Maomi.LLM.Runtime.Models.Translation.Marian;
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using Maomi.LLM.Runtime.Onnx;
using V4 = Maomi.LLM.Runtime.Models.Jev.JevOS.JevOsRuntime;
using V5 = Maomi.LLM.Runtime.Models.Jev.JevOS.V5.JevOsRuntime;

// One process per catalog entry. Each timed call produces one complete response.
var id = Environment.GetEnvironmentVariable("MODEL_ID")!;
if (id is "alt-m2m" or "alt-opus")
{
    Probe(id, $"models/{id}/model.safetensors");
    return;
}
var entry = ModelCatalog.Get(id);
string dir = Path.Combine("models", id);
string path = Path.Combine(dir, id switch
{
    "m2m100-418m" => "maomi-m2m100-f32/model.safetensors",
    "opus-mt-en-zh" => "gguf/maomi-marian-en-zh-f32.gguf",
    _ => entry.Entry
});
if (!File.Exists(path)) throw new FileNotFoundException(path);
using var process = Process.GetCurrentProcess();
static double PeakMiB() => OperatingSystem.IsWindows() ? Process.GetCurrentProcess().PeakWorkingSet64 / 1048576d : long.Parse(File.ReadLines("/proc/self/status")
    .First(s => s.StartsWith("VmHWM:")).Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries)[1]) / 1024d;
double load = 0;
T Load<T>(Func<T> open)
{
    long start = Stopwatch.GetTimestamp();
    T model = open();
    load = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    Console.Error.WriteLine($"{id} loaded {load:F1} ms");
    return model;
}
void Measure<T>(Func<T> run, Func<T,object> quality, int minimum = 3)
{
    long t = Stopwatch.GetTimestamp();
    var first = run();
    double firstMs = Stopwatch.GetElapsedTime(t).TotalMilliseconds;
    Console.Error.WriteLine($"{id} first {firstMs:F2} ms");
    var times = new List<double>();
    var cpu = process.TotalProcessorTime;
    var start = Stopwatch.GetTimestamp();
    do
    {
        t = Stopwatch.GetTimestamp();
        var result = run();
        times.Add(Stopwatch.GetElapsedTime(t).TotalMilliseconds);
        GC.KeepAlive(result);
    } while (times.Count < minimum || Stopwatch.GetElapsedTime(start).TotalSeconds < 1);
    double wall = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    double cpuMs = (process.TotalProcessorTime - cpu).TotalMilliseconds;
    double peak = PeakMiB();
    times.Sort();
    int n = times.Count;
    double p50 = (times[(n-1)/2] + times[n/2])/2;
    var stats = new { id, path, avx2 = Avx2.IsSupported, vcpu = Environment.ProcessorCount, load, firstMs,
        n, p50, mean = times.Average(), min = times[0], max = times[^1], cpuMs, wall,
        cpuPercent = 100*cpuMs/wall/Environment.ProcessorCount, peakMiB = peak };
    Console.Error.WriteLine(JsonSerializer.Serialize(stats));
    var score = quality(first);
    Console.WriteLine(JsonSerializer.Serialize(new { stats, score }));
}
if (entry.Kind == ModelKind.Reference)
{
    Probe(id, path);
    return;
}
static void Probe(string id, string path)
{
    if (!File.Exists(path)) throw new FileNotFoundException(path);
    // Probe the closest available adapters. A failed load has no inference timing.
    var loader = new ModelLoader(new() { MaxControlledBytes = 8L << 30 },
        adapters: new(OxrRuntime.Adapter, HunyuanTranslationRuntime.Adapter, M2M100TranslationRuntime.Adapter,
            MarianTranslationRuntime.Adapter, PpOcrV5Runtime.Adapter, PpOcrV6Runtime.Adapter));
    using var cpu = loader.CpuScheduler;
    try
    {
        using var loaded = loader.Load(path);
        throw new InvalidOperationException("Recheck catalog: unexpected reference accepted.");
    }
    catch (EngineException failure)
    {
        Console.WriteLine(JsonSerializer.Serialize(new { id, path, unsupported = failure.Code.ToString(), reason = failure.Message }));
    }
}
if (entry.Group == "Embedding")
{
    using var model = Load(() => Retrieval.Open(id, path));
    var test = new Retrieval(model, id);
    Measure(test.Query, test.Check);
}
else if (id.StartsWith("pp-ocrv6-") && id.EndsWith("-det-onnx"))
{
    var page = OcrImage.Load("models/images/agenda.png");
    using var detector = Load(() => PpOcrV6Runtime.LoadDetector(path));
    Measure(() => detector.Detect(page.AsView()), boxes => new { boxes.Count, boxes });
}
else if (id.StartsWith("pp-ocr"))
{
    int[] lines = id.EndsWith("-en") ? [2,3,5] : [0,1,2,3,4,5];
    string[] expected = ["猫咪智能助手","中文文字识别","Hello world","CPU inference","订单编号2026","OpenAI 12345"];
    var images = lines.ToDictionary(i => i, i => OcrImage.Load($"models/images/line-{i}.png"));
    if (id is "pp-ocrv6-small-rec-onnx" or "pp-ocrv6-medium-rec-onnx" ||
        !path.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase))
    {
        using var native = Load(() => id.StartsWith("pp-ocrv5-") ? PpOcrV5Runtime.Load(path) : PpOcrV6Runtime.Load(path));
        string Recognize(int i) => native.Run(images[i].AsView()).Text;
        Measure(() => Recognize(2), _ => lines.Select(i => new { i, expected = expected[i], actual = Recognize(i) }).ToArray());
        return;
    }
    var loader = new ModelLoader(new() { MaxControlledBytes = 256L << 20 });
    using var cpu = loader.CpuScheduler;
    using var model = Load(() => loader.LoadOnnx(path, [1,3,48,320]));
    double open = load;
    var labels = JsonSerializer.Deserialize<string[]>(File.ReadAllText(id + ".json"))!;
    if (labels.Length != model.Output.Shape[^1]) throw new InvalidDataException("Wrong label count");
    using var session = Load(() => model.CreateTop1Session());
    load += open;
    var input = new float[model.Input.Elements];
    var scratch = new byte[input.Length];
    var ids = new int[session.Rows];
    var scores = new float[session.Rows];
    string Read(int i)
    {
        PaddleCtcPreprocessor.Prepare48x320(images[i].AsView(),scratch,input);
        session.Run(input, ids, scores);
        return CtcDecoder.DecodeTop1(ids,scores,labels).Text;
    }
    Measure(() => Read(2), _ => lines.Select(i => new { i, expected = expected[i], actual = Read(i) }).ToArray());
}
else if (id == "oxr-1.0")
{
    var img = OcrImage.Load("models/images/agenda.png");
    await using var model = Load(() => OxrRuntime.Load(path));
    Measure(() => model.RecognizeAsync(img.AsView(), maxNewTokens: 256).GetAwaiter().GetResult(),
        result => new { result.Content, tokens = result.GeneratedTokenIds.Count, termination = result.Termination.ToString() }, 1);
}
else if (id == "maomi-jev-reference")
{
    using var model = Load(() => JevRuntime.Load(path));
    sbyte[] input = new sbyte[16];
    Measure(() => model.Run(input, "example.txt"), _ =>
    {
        using var vectors = JsonDocument.Parse(File.ReadAllBytes("parity_vectors.json"));
        int correct = 0, total = 0;
        foreach (var chain in vectors.RootElement.EnumerateArray().GroupBy(v => v.GetProperty("sequence").GetInt32()))
        {
            if (chain.First().GetProperty("h").EnumerateArray().Any(v => v.GetInt32()!=0)) continue;
            model.Session.Reset();
            foreach (var row in chain)
            {
                sbyte[] Values(string key) => row.GetProperty(key).EnumerateArray().Select(v=>v.GetSByte()).ToArray();
                var result = model.Run(Values("x")[..16],row.GetProperty("name").GetString()!);
                total++;
                if (result.NextState.SequenceEqual(Values("h_next")) && result.Logits.SequenceEqual(Values("logit")) &&
                    result.Scores.SequenceEqual(row.GetProperty("scores").EnumerateArray().Select(v=>v.GetByte()))) correct++;
            }
        }
        return new { correct, total };
    });
}
else if (id.StartsWith("jevos-"))
{
    (string fact,string question,bool expected)[] cases = [
        ("The train is late.", "Is it late?",true),("The library is closed.","Is it open?",false),
        ("The bus seats 10 people.","Can 12 people sit?",false),("It costs $8.","Is $10 enough?",true),
        ("Ava arrived before Tom.","Did Tom arrive first?",false),("No rooms are free.","Is the hotel full?",true),
        ("The box is red.","Is the box blue?",false),("The event starts at noon.","Does it start at 12 pm?",true)];
    void Check(Func<string,string,bool> ask) => Measure(() => ask(cases[0].fact,cases[0].question),
        _ => cases.Select(c => new { c.fact, c.question, c.expected, actual = ask(c.fact,c.question) }).ToArray());
    if (id == "jevos-v5") { using var model = Load(() => V5.Load(path)); Check((a,b) => model.Session.Run(a,b).Answer); }
    else { using var model = Load(() => V4.Load(path)); Check((a,b) => model.Session.Run(a,b).Answer); }
}
else if (id is "verdict-small" or "watt-flash-0.1")
{
    using var model = Load(() => id == "verdict-small" ? VerdictSmallRuntime.Load(path) : WattFlashRuntime.Load(path));
    DecisionOption[] options = [new("billing","Payments and refunds"),new("technical","Errors and outages")];
    string Choose(string text) => model.Choose(text,"Classify the support request.",options).Label;
    (string text,string expected)[] cases = [
        ("I was billed twice. Please refund the duplicate.","billing"),
        ("My invoice shows the wrong tax.","billing"),("The app crashes on startup.","technical"),
        ("The server returns HTTP 503.","technical"),("How do I change my credit card?","billing"),
        ("I cannot upload a photo.","technical"),("I need a receipt for my last payment.","billing"),
        ("The checkout page freezes before I can pay.","technical")];
    Measure(() => Choose(cases[0].text),_=>cases.Select(c => new { c.text,c.expected,actual=Choose(c.text) }).ToArray());
}
else
{
    string[] inputs = ["The server uses TCP port 8080.", "Do not delete the backup.", "The meeting starts at 9 am.", "I paid 25 dollars for two books."];
    void Test(Func<string,string> translate) => Measure(() => translate(inputs[0]),
        first => inputs.Select((text,i) => new { text, actual = i == 0 ? first : translate(text) }).ToArray());
    switch(id)
    {
        case "hy-mt3-1.8b": { using var m=Load(()=>HunyuanTranslationRuntime.Load(path)); Test(t=>m.Translate(t)); break; }
        case "index-translate-2b": { using var m=Load(()=>IndexTranslateRuntime.Load(path)); Test(t=>m.Translate(t)); break; }
        case "plamo-3-translate-0.8b": { using var m=Load(()=>PlamoTranslationRuntime.Load(path)); Test(t=>m.Translate(t)); break; }
        case "small100": case "m2m100-418m": { using var m=Load(()=>M2M100TranslationRuntime.Load(path)); Test(t=>m.Translate(t)); break; }
        case "opus-mt-en-zh": { using var m=Load(()=>MarianTranslationRuntime.Load(path)); Test(t=>m.Translate(t)); break; }
        default: throw new NotSupportedException(id);
    }
}
