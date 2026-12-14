#:property PublishAot=false
#:property IsAotCompatible=false
#:property PublishTrimmed=false
#:property EnableTrimAnalyzer=false
#:project ../src/Maomi.LLM.Runtime/Maomi.LLM.Runtime.csproj
using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (args.Length < 3) throw new ArgumentException("Expected baseline-dir candidate-dir micro or family gguf threads.");
if ((OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
Assembly Load(int i, string family)
{
    var path = Path.GetFullPath(Path.Combine(args[i], $"Maomi.LLM.Runtime.Translation.{family}.dll"));
    return new AssemblyLoadContext(null, isCollectible: true).LoadFromAssemblyPath(path);
}
if (args is [_, _, "micro" or "context", ..])
{
    if (args.Length > 5) throw new ArgumentException("Expected micro [format [threads]].");
    (uint encoding, int elements, int bytes) = (args.Length > 3 ? args[3] : "Q4_K") switch
    {
        "Q4_K" => (12u, 256, 144),
        "Q6_K" => (14u, 256, 210),
        "Q8_0" => (8u, 32, 34),
        _ => throw new ArgumentException("Expected Q4_K, Q6_K or Q8_0.")
    };
    int degree = args.Length == 5 ? int.Parse(args[4]) : 1;
    using var scheduler = new CpuScheduler(degree);
    var cpu = CpuKernelDispatch.Prepare();
    Project Bind(int i)
    {
        var type = Load(i, "Hunyuan").GetType("Maomi.LLM.Runtime.Models.Translation.QuantProjection", true)!;
        var instance = Activator.CreateInstance(type, BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public,
            null, [scheduler, degree, cpu, encoding], null)!;
        return type.GetMethod("Run", BindingFlags.Instance | BindingFlags.NonPublic)!.CreateDelegate<Project>(instance);
    }
    Project[] run = [Bind(0), Bind(1)];
    var random = new Random(2412);
    Console.WriteLine("width,rows,columns,sample,baseline_ms,candidate_ms");
    foreach (int width in new[] { 1536, 2048, 6144 })
    foreach (int rows in args[2] == "context" ? new[] { 96, 192, 258, 384, 512 } : new[] { 1, 3, 60, 129 })
    {
        int columns = (args[2] == "context" ? 786432 : rows == 1 ? 25165824 : rows == 3 ? 6291456 : 1572864) / width;
        var w = new byte[width * columns / elements * bytes];
        var x = new float[width * rows];
        random.NextBytes(w);
        for (int i = 0; i < w.Length; i += bytes)
        {
            int offset = encoding == 14 ? i + 208 : i;
            // Keep Q8 bases in the normal Half range. Tiny synthetic bases
            // overstate the cost of Half conversion in older decoders.
            double scale = encoding switch
            {
                8 => 0.00015 + random.NextDouble() * 0.00025,
                14 => 0.000007 + random.NextDouble() * 0.00001,
                _ => 0.00001 + random.NextDouble() * 0.0001
            };
            BinaryPrimitives.WriteHalfLittleEndian(w.AsSpan(offset), (Half)scale);
            if (encoding == 12)
                BinaryPrimitives.WriteHalfLittleEndian(w.AsSpan(i + 2), (Half)(random.NextDouble() * 0.001));
        }
        for (int i = 0; i < x.Length; i++) x[i] = random.NextSingle() - 0.5f;
        float[][] y = [new float[columns * rows], new float[columns * rows]];
        var elapsed = new double[2];
        for (int sample = -1; sample <= 10; sample++)
        {
            for (int s = 0; s < 2; s++)
            {
                int i = (sample + s) & 1;
                long start = Stopwatch.GetTimestamp();
                if (degree == 1) run[i](w, x, y[i], rows, default);
                else scheduler.Execute(ct => run[i](w, x, y[i], rows, ct));
                elapsed[i] = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            }
            if (!MemoryMarshal.AsBytes(y[0].AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(y[1].AsSpan())))
                throw new InvalidDataException($"Output drift at {width} x {rows}.");
            if (sample > 0) Console.WriteLine($"{width},{rows},{columns},{sample},{elapsed[0]:F6},{elapsed[1]:F6}");
        }
    }
    return;
}

if (args.Length is < 5 or > 7 || args[2] is not ("Hunyuan" or "Plamo" or "IndexTranslate"))
    throw new ArgumentException("Expected baseline-dir candidate-dir family weight-file threads [fixed|long [pairs]].");
string scene = args.Length >= 6 ? args[5] : "fixed";
int pairs = args.Length == 7 ? int.Parse(args[6]) : 4;
if (scene is not ("fixed" or "long") || pairs is < 2 or > 64 || pairs % 2 != 0)
    throw new ArgumentException("Expected fixed or long and an even pair count in 2..64.");
int threads = int.Parse(args[4]);
await using var left = new Runner(Load(0, args[2]), args[2], args[3], threads, scene);
await using var right = new Runner(Load(1, args[2]), args[2], args[3], threads, scene);
var reference = await left.Run();
if (reference != await right.Run()) throw new InvalidDataException("Warmup mismatch.");
_ = left.Metrics;
_ = right.Metrics;
int sampleIndex = 0;
foreach (var version in string.Concat(Enumerable.Repeat("ABBABAAB", (pairs + 3) / 4)).Take(2 * pairs))
{
    var runner = version == 'A' ? left : right;
    if (await runner.Run() != reference) throw new InvalidDataException("Output mismatch.");
    Console.WriteLine(JsonSerializer.Serialize(new { family = args[2], format = runner.Profile, threads,
        scene, input = runner.InputCount, generated = runner.GeneratedCount, version, sample = ++sampleIndex, ms = runner.Ms, firstMs = runner.FirstMs, decodeMs = runner.Ms - runner.FirstMs,
        reference.Ids, reference.Text, peak = runner.Peak, metrics = runner.Metrics }));
}

sealed class Runner : IAsyncDisposable
{
    readonly ModelLoader loader;
    readonly LoadedModel model;
    readonly InferenceRuntime runtime;
    readonly IAsyncDisposable session;
    readonly MethodInfo submit;
    readonly object?[] arguments;
    public double Ms { get; private set; }
    public double FirstMs { get; private set; }
    readonly Func<double[]>? collect;
    public double[]? Metrics => collect?.Invoke();
    public int InputCount { get; private set; }
    public int GeneratedCount { get; }
    public int Peak => loader.CpuScheduler.HighWaterCompute;
    public string Profile => model.Descriptor.ValidatedProfile!.ProfileName!;

    public Runner(Assembly assembly, string family, string path, int threads, string scene)
    {
        collect = assembly.GetType("Maomi.LLM.Runtime.Models.SpareCpuWork")?
            .GetMethod("TakeMetrics", BindingFlags.Static | BindingFlags.NonPublic)?.CreateDelegate<Func<double[]>>();
        var host = assembly.GetExportedTypes().Single(t => t.GetProperty("Adapter", BindingFlags.Static | BindingFlags.Public) != null);
        var adapter = (ModelAdapter)host.GetProperty("Adapter")!.GetValue(null)!;
        loader = new ModelLoader(new() { MaxControlledBytes = 7L << 30, MaxCpuConcurrency = threads },
            adapters: new ModelAdapterRegistry(adapter));
        model = loader.Load(path);
        runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxOperationStateBytes = 105L << 20, StreamBufferCapacity = 192 });
        var create = host.GetMethods().Single(m => m.Name.EndsWith("TranslationSession", StringComparison.Ordinal)
            && m.GetParameters()[0].ParameterType == typeof(InferenceRuntime));
        var optionsType = create.GetParameters()[2].ParameterType;
        var options = Activator.CreateInstance(optionsType);
        GeneratedCount = scene == "long" ? 2 : 16;
        optionsType.GetProperty("MaxNewTokens")!.SetValue(options, GeneratedCount);
        optionsType.GetProperty("MaxProjectionThreads")!.SetValue(options, threads);
        session = (IAsyncDisposable)create.Invoke(null, [runtime, model, options, null])!;
        submit = session.GetType().GetMethod("Submit")!;
        const string paragraph = "The morning train was delayed by heavy snow. Passengers who missed their connection " +
            "can exchange their tickets at the station or take the next bus to the airport at no extra cost.";
        string source = scene == "long" ? string.Join(' ', Enumerable.Repeat(paragraph, 10)) : paragraph;
        var request = Activator.CreateInstance(submit.GetParameters()[0].ParameterType, source, "en", family == "Plamo" ? "zh-hans" : "zh");
        arguments = [request, new InferenceSubmissionOptions { Streaming = true }, CancellationToken.None];
    }

    public async Task<(string Ids, string Text)> Run()
    {
        static object Get(object target, string name) => target.GetType().GetProperty(name)!.GetValue(target)
            ?? throw new InvalidDataException(name);
        var ids = new List<int>();
        long start = Stopwatch.GetTimestamp();
        object task = submit.Invoke(session, arguments)!;
        await foreach (var ev in (IAsyncEnumerable<InferenceEvent>)Get(task, "Events"))
        {
            if (ev.IsTerminal) continue;
            if (ids.Count == 0) FirstMs = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            ids.Add(int.Parse(ev.Delta!));
        }
        var completion = (Task)Get(task, "Completion");
        await completion;
        Ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        var result = Get(Get(completion, "Result"), "Output");
        InputCount = (int)Get(result, "InputTokenCount");
        if (ids.Count != GeneratedCount || !(bool)Get(result, "ForcedEos") ||
            !ids.SequenceEqual((IReadOnlyList<int>)Get(result, "GeneratedTokenIds")) ||
            Peak > loader.CpuScheduler.MaxConcurrency)
            throw new InvalidDataException("Invalid decode or CPU budget.");
        return (string.Join(' ', (IReadOnlyList<int>)Get(result, "TokenIds")), (string)Get(result, "Text"));
    }

    public async ValueTask DisposeAsync()
    {
        await session.DisposeAsync();
        await runtime.DisposeAsync();
        model.Dispose();
        loader.CpuScheduler.Dispose();
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || loader.CpuScheduler.ActiveCompute != 0)
            throw new InvalidOperationException("Outstanding translation resources.");
    }
}

delegate void Project(ReadOnlySpan<byte> weights, ReadOnlySpan<float> input, Span<float> output, int rows, CancellationToken ct);
