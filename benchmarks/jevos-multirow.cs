#:property PublishAot=false
#:property IsAotCompatible=false
#:property PublishTrimmed=false
#:property EnableTrimAnalyzer=false
#:project ../src/Maomi.LLM.Runtime.Jev.JevOS/Maomi.LLM.Runtime.Jev.JevOS.csproj
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev.JevOS;

if (args.Length != 3) throw new ArgumentException("Expected GGUF path, permits and repetitions.");
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
int permits = int.Parse(args[1]), rounds = int.Parse(args[2]);
ArgumentOutOfRangeException.ThrowIfLessThan(rounds, 1);
using var process = Process.GetCurrentProcess();
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
    process.ProcessorAffinity = nint.Parse(mask);
var loader = new ModelLoader(JevOsRuntime.CreateEngineOptions() with { MaxCpuConcurrency = permits },
    adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
using var cpu = loader.CpuScheduler;
using (var model = loader.Load(args[0]))
using (var session = model.CreateJevOsSession())
{
    Console.WriteLine("permits,tokens,round,wall_ms,peak,logit0,logit1,probability,trace_sha256");
    int[] sizes = permits == 1 ? [26, 96] : [26, 96, 256];
    var samples = sizes.Select(n => Enumerable.Range(1, n).ToArray()).ToArray();
    var reference = new JevOsResult[sizes.Length];
    var hashes = new string[sizes.Length];
    for (int i = 0; i < samples.Length; i++)
    {
        var first = session.RunTokens(samples[i], captureDiagnostics: true);
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        foreach (var item in first.Diagnostics!.OrderBy(x => x.Key, StringComparer.Ordinal))
            hash.AppendData(MemoryMarshal.AsBytes(item.Value.ToArray().AsSpan()));
        hashes[i] = Convert.ToHexStringLower(hash.GetHashAndReset());
        reference[i] = first with { Diagnostics = null };
    }
    for (int r = 1; r <= rounds; r++)
    for (int k = 0; k < samples.Length; k++)
    {
        int i = (k + r) % samples.Length;
        long start = Stopwatch.GetTimestamp();
        var value = session.RunTokens(samples[i]);
        double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
        if (value != reference[i] || cpu.HighWaterCompute > permits)
            throw new InvalidDataException("Numerical drift or CPU budget exceeded.");
        Console.WriteLine($"{permits},{value.PromptTokens},{r},{elapsed:F4},{cpu.HighWaterCompute},{value.NoLogit:R},{value.YesLogit:R},{value.YesProbability:R},{hashes[i]}");
    }
}
if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || cpu.ActiveCompute != 0)
    throw new InvalidDataException("Outstanding resources.");
