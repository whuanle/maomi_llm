#:property PublishAot=false
#:property IsAotCompatible=false
#:property PublishTrimmed=false
#:property EnableTrimAnalyzer=false
#:project ../src/Maomi.LLM.Runtime.Jev.JevOS/Maomi.LLM.Runtime.Jev.JevOS.csproj
#:project ../src/Maomi.LLM.Runtime.Jev.JevOS.V5/Maomi.LLM.Runtime.Jev.JevOS.V5.csproj
using System.Diagnostics;
using System.Globalization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
#if JEV_V5
using Maomi.LLM.Runtime.Models.Jev.JevOS.V5;
#else
using Maomi.LLM.Runtime.Models.Jev.JevOS;
#endif

if (args.Length is < 3 or > 4) throw new ArgumentException("Expected GGUF path, CPU permits, rounds and optional group size (1..3).");
CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
int permits = int.Parse(args[1]), rounds = int.Parse(args[2]);
ArgumentOutOfRangeException.ThrowIfLessThan(rounds, 1);
if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("TRANSLATION_CPU_MASK") is string mask)
    Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
var loader = new ModelLoader(JevOsRuntime.CreateEngineOptions() with { MaxCpuConcurrency = permits },
    adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
using var cpu = loader.CpuScheduler;
using (var model = loader.Load(args[0]))
{
    await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 3, MaxSessions = 3 });
    var sessions = Enumerable.Range(0, 3).Select(_ => model.CreateJevOsInferenceSession(runtime)).ToArray();
    (string Evidence, string Question)[] prompts = [
        ("The morning train was delayed by snow.", "Is the train on time?"),
        ("The city library will reopen next month after repairs to the roof.", "Is the library closed for repairs?"),
        ("Your ticket is valid until midnight.", "Is the ticket valid tomorrow?")];
    Console.WriteLine("permits,size,round,mode,group_ms,tokens,peak");
    foreach (int size in args.Length == 4 ? new[] { int.Parse(args[3]) } : new[] { 2, 3 })
    {
        if (size is < 1 or > 3) throw new ArgumentOutOfRangeException(nameof(size));
        var input = prompts[..size];
        JevOsResult[]? reference = null;
        string[] modes = size == 1 ? ["serial"] : ["serial", "concurrent", "batch"];
        for (int round = 0; round <= rounds; round++)
        for (int k = 0; k < modes.Length; k++)
        {
            string mode = modes[(round + (round % 2 == 0 ? k : 2 - k)) % modes.Length];
            var output = new JevOsResult[size];
            long start = Stopwatch.GetTimestamp();
            async Task Single(int i)
            {
                var r = await sessions[i].Submit(JevOsRequest.Run(input[i].Evidence, input[i].Question)).Completion;
                output[i] = Read(r).Binary!;
            }
            if (mode == "serial")
                for (int i = 0; i < size; i++) await Single(i);
            else if (mode == "concurrent")
                await Task.WhenAll(Enumerable.Range(0, size).Select(Single));
            else
                output = Read(await sessions[0].Submit(JevOsRequest.RunBatch(input)).Completion).Batch!.ToArray();
            double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            reference ??= output;
            if (!reference.SequenceEqual(output) || cpu.HighWaterCompute > permits)
                throw new InvalidDataException($"JevOS {mode} parity or CPU permits");
            if (round > 0)
                Console.WriteLine($"{permits},{size},{round},{mode},{ms:F3},{output.Sum(x => x.PromptTokens)},{cpu.HighWaterCompute}");
        }
    }
    foreach (var session in sessions) await session.DisposeAsync();
}
if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || cpu.ActiveCompute != 0)
    throw new InvalidOperationException("Outstanding resources.");

static JevOsOutput Read(InferenceResult<JevOsOutput> r) => r.Output ?? throw new InvalidDataException(r.Error?.Message);
