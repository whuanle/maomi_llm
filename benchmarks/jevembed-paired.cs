#:property PublishAot=false
#:property IsAotCompatible=false
#:property PublishTrimmed=false
#:property EnableTrimAnalyzer=false
#:project ../src/Maomi.LLM.Runtime/Maomi.LLM.Runtime.csproj
#:project ../src/Maomi.LLM.Runtime.Embedding/Maomi.LLM.Runtime.Embedding.csproj
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Runtime.Loader;
using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Embedding;

if (args.Length != 4) throw new ArgumentException("models-root baseline-dir candidate-dir permits");
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
Console.WriteLine("model,tokens,permits,request,version,ms,vector_sha256");
foreach (var (profile, folder, width) in new[] {
    ("Qwen2", "jevembed-kalm-mini", 896), ("Qwen3", "jevembed-qwen3-0.6b", 1024) })
{
    string file = Path.Combine(args[0], folder, "maomi", "jevembed-f32.gguf");
    int permits = int.Parse(args[3]);
    using var a = new Runner(args[1], profile, file, permits);
    using var b = new Runner(args[2], profile, file, permits);
    foreach (int tokens in new[] { 3, 16, 64, 256 })
    {
        string input = tokens == 3 ? "hello world" : string.Join(' ', Enumerable.Repeat("word", tokens - 1));
        string expected = a.Run(input, tokens, width);
        if (b.Run(input, tokens, width) != expected) throw new InvalidDataException("Warmup mismatch");
        int request = 0;
        foreach (char version in "ABBABAAB")
        {
            var runner = version == 'A' ? a : b;
            if (runner.Run(input, tokens, width) != expected) throw new InvalidDataException("Embedding mismatch");
            Console.WriteLine($"{profile},{tokens},{permits},{++request},{version},{runner.Elapsed:F3},{expected}");
        }
    }
}

sealed class Runner : IDisposable
{
    readonly AssemblyLoadContext context = new(null, isCollectible: true);
    readonly ModelLoader loader;
    readonly LoadedModel model;
    readonly IEmbeddingSession session;
    public double Elapsed { get; private set; }

    public Runner(string directory, string profile, string file, int permits)
    {
        var path = Path.GetFullPath(Path.Combine(directory, "Maomi.LLM.Runtime.Embedding.JevEmbed.dll"));
        var host = context.LoadFromAssemblyPath(path).GetExportedTypes().Single(t => t.Name == "JevEmbedRuntime");
        var adapter = (ModelAdapter)host.GetProperty(profile + "Adapter")!.GetValue(null)!;
        loader = new ModelLoader(new() { MaxControlledBytes = 5L << 30, MaxCpuConcurrency = permits },
            adapters: new ModelAdapterRegistry(adapter));
        model = loader.Load(file);
        session = (IEmbeddingSession)host.GetMethod("CreateJevEmbedSession")!.Invoke(null, [model, null])!;
        Console.Error.WriteLine($"{profile} {directory} {loader.Budget.ReservedBytes} reserved bytes");
    }

    public string Run(string input, int tokens, int width)
    {
        long start = Stopwatch.GetTimestamp();
        var result = session.Run(input);
        Elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        float[] vector = result.Vector.ToArray();
        if (result.Truncated || result.TokenCount != tokens || vector.Length != width ||
            !vector.All(float.IsFinite) || Math.Abs(vector.Sum(x => (double)x * x) - 1) > 1e-5)
            throw new InvalidDataException("Invalid embedding");
        return Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(vector.AsSpan())));
    }

    public void Dispose()
    {
        session.Dispose();
        model.Dispose();
        loader.CpuScheduler.Dispose();
        context.Unload();
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
            throw new InvalidOperationException("Outstanding embedding resources.");
    }
}
