#:property PublishAot=false
#:property IsAotCompatible=false
#:property PublishTrimmed=false
#:property EnableTrimAnalyzer=false
#:project ../src/Maomi.LLM.Runtime/Maomi.LLM.Runtime.csproj
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;

// Keep both versions of each model resident and interleave requests on the
// same CPU. Supply two trusted release directories containing the family DLLs.
if (args.Length is < 3 or > 6 || (args.Length == 6 && args[5] is not ("long" or "paragraph")))
    throw new ArgumentException("Expected models-root baseline-dir candidate-dir [permits] [family] [long|paragraph].");
string scenario = args.Length == 6 ? args[5] : "short";
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
int permits = args.Length > 3 ? int.Parse(args[3]) : 1;
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
Console.WriteLine("model,request,version,ms,ids,text,generated,forced");
bool matched = false;
foreach (var (family, path) in new[]
{
    ("M2M100", "m2m100-418m/maomi-m2m100-f32"),
    ("M2M100", "small100/maomi-m2m100-f32"),
    ("Hunyuan", "hy-mt3-1.8b/maomi-hunyuan-bf16"),
    ("Plamo", "plamo-3-translate-0.8b/maomi-plamo-bf16/reference-v2-contextual-decoder"),
    ("IndexTranslate", "index-translate-2b/maomi-indextranslate-bf16/reference-v2-standalone-config")
})
{
    if (args.Length > 4 && !family.Equals(args[4], StringComparison.OrdinalIgnoreCase)) continue;
    matched = true;
    string file = Path.Combine(args[0], path, "model.safetensors");
    using var a = new Runner(args[1], family, file, permits, scenario);
    using var b = new Runner(args[2], family, file, permits, scenario);
    var reference = a.Run();
    if (reference != b.Run()) throw new InvalidDataException(path + " warmup mismatch.");
    if (scenario == "paragraph" && reference.Forced) throw new InvalidDataException(path + " truncated paragraph.");
    int i = 0;
    foreach (char version in "ABBABAAB")
    {
        var runner = version == 'A' ? a : b;
        var result = runner.Run();
        if (result != reference) throw new InvalidDataException(path + " output mismatch.");
        Console.WriteLine($"{path.Split('/')[0]},{++i},{version},{runner.Elapsed:F3},{result.Ids},\"{result.Text.Replace("\"", "\"\"")}\",{result.Generated},{result.Forced}");
    }
}

if (!matched) throw new ArgumentException("Unknown translation family.");

sealed class Runner : IDisposable
{
    readonly AssemblyLoadContext context = new(null, isCollectible: true);
    readonly ModelLoader loader;
    readonly LoadedModel model;
    readonly IDisposable session;
    readonly MethodInfo run;
    readonly object?[] arguments;
    public double Elapsed { get; private set; }

    public Runner(string dir, string family, string file, int permits, string scenario)
    {
        var dll = Path.GetFullPath(Path.Combine(dir, $"Maomi.LLM.Runtime.Translation.{family}.dll"));
        var assembly = context.LoadFromAssemblyPath(dll);
        var types = assembly.GetExportedTypes();
        var host = types.Single(t => t.GetProperty("Adapter", BindingFlags.Static | BindingFlags.Public) != null);
        var adapter = (ModelAdapter)host.GetProperty("Adapter")!.GetValue(null)!;
        loader = new ModelLoader(new() { MaxControlledBytes = 7L << 30, MaxCpuConcurrency = permits },
            adapters: new ModelAdapterRegistry(adapter));
        model = loader.Load(file);
        var create = host.GetMethods().Single(m => m.Name.EndsWith("TranslationSession", StringComparison.Ordinal)
            && m.GetParameters()[0].ParameterType == typeof(LoadedModel));
        object? options = null;
        if (scenario == "long")
        {
            var optionsType = create.GetParameters()[1].ParameterType;
            options = Activator.CreateInstance(optionsType);
            optionsType.GetProperty("MaxNewTokens")!.SetValue(options, 2);
        }
        session = (IDisposable)create.Invoke(null, [model, options])!;
        run = session.GetType().GetMethod("Run")!;
        var requestType = run.GetParameters()[0].ParameterType;
        string source = family == "M2M100" ? "Hello, world!" : "The train arrives at noon.";
        if (scenario == "long") source = string.Join(' ', Enumerable.Repeat(source, 12));
        if (scenario == "paragraph")
            source = "The morning train was delayed by heavy snow. Passengers who missed their connection " +
                "can exchange their tickets at the station or take the next bus to the airport at no extra cost.";
        var request = Activator.CreateInstance(requestType, source, "en", family == "Plamo" ? "zh-hans" : "zh");
        arguments = [request, CancellationToken.None];
    }

    public (string Ids, string Text, bool Forced, int Generated) Run()
    {
        long start = Stopwatch.GetTimestamp();
        var result = run.Invoke(session, arguments)!;
        Elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        object Get(string name) => result.GetType().GetProperty(name)!.GetValue(result)!;
        return (string.Join(' ', (IReadOnlyList<int>)Get("TokenIds")), (string)Get("Text"),
            (bool)Get("ForcedEos"), (int)Get("GeneratedTokenCount"));
    }

    public void Dispose()
    {
        session.Dispose();
        model.Dispose();
        loader.CpuScheduler.Dispose();
        context.Unload();
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
            throw new InvalidOperationException("Outstanding translation resources.");
    }
}
