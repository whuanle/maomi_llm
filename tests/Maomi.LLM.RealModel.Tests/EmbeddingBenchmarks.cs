using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.RealModel.Tests;

// Explicit dev-only suite, excluded from all. Every timed call is the actual public API.
internal static class EmbeddingBenchmarks
{
    internal static void Run(RealAssetContext context)
    {
        const int warmup = 1, repetitions = 3;
        foreach (string precision in new[] { "f32", "f16", "q8_0" })
        foreach (CpuKernelMode mode in new[] { CpuKernelMode.Scalar, CpuKernelMode.Auto })
        foreach (var workload in new[] { ("short", "hello world"), ("max256", string.Join(' ', Enumerable.Repeat("hello",254))) })
        foreach (var concurrency in new[] { (1,1), (4,1), (4,2), (4,4) })
        {
            string path = context.Model($"gguf/minilm-l6-v2-{precision}.gguf");
            string sha = Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path)));
            string expected = precision == "f32" ? "a479633e1b70d61f6cecc720542e0e7aeaa4c7dae021c526a7be855223d6b62f" : precision == "f16" ? "23a31aeead48266a291984c18d4131aed3f921faea97c70926c7721e2a034cf2" : "aa31bceecfaa67751d132597a36c3e7b019f2d7e766490d00f0c960bf1343281";
            if (sha != expected) throw new InvalidDataException($"Benchmark model SHA mismatch: {path}");
            int workers = concurrency.Item1, permits = concurrency.Item2;
            ModelLoader loader = ModuleComposition.CreateLoader(new() { MaxControlledBytes = 512L*1024*1024, MaxCpuConcurrency = permits, CpuKernels = new() { Mode = mode, Fma = FmaMode.Disabled } });
            using LoadedModel model = loader.Load(path);
            var sessions = Enumerable.Range(0,workers).Select(_ => model.CreateMiniLmEmbeddingSession()).ToArray();
            long ledger = loader.Budget.ReservedBytes;
            using var ready = new CountdownEvent(workers); using var start = new ManualResetEventSlim();
            Task<BenchSample[]>[] tasks = sessions.Select(session => Task.Factory.StartNew(() =>
            {
                using (session)
                {
                    // No borrowed span crosses a worker boundary. Each worker owns its session.
                    try { for (int i=0;i<warmup;i++) session.Run(workload.Item2); }
                    finally { ready.Signal(); }
                    start.Wait();
                    BenchSample[] samples = new BenchSample[repetitions];
                    for (int i=0;i<repetitions;i++)
                    {
                        long allocated = GC.GetAllocatedBytesForCurrentThread(), ticks = Stopwatch.GetTimestamp();
                        var result = session.Run(workload.Item2);
                        double ms = Stopwatch.GetElapsedTime(ticks).TotalMilliseconds;
                        long bytes = GC.GetAllocatedBytesForCurrentThread()-allocated;
                        if (result.TokenCount != (workload.Item1 == "short" ? 4 : 256) || result.Vector.Any(v => !float.IsFinite(v))) throw new InvalidDataException("Benchmark actual result invalid");
                        samples[i] = new() { Milliseconds = ms, AllocatedBytes = bytes };
                    }
                    return samples;
                }
            },CancellationToken.None,TaskCreationOptions.LongRunning,TaskScheduler.Default)).ToArray();
            if (!ready.Wait(TimeSpan.FromMinutes(5))) { start.Set(); Task.WaitAll(tasks); throw new TimeoutException("Benchmark warmup timeout"); }
            using Process process = Process.GetCurrentProcess(); process.Refresh(); long wsBefore = process.WorkingSet64;
            var wall = Stopwatch.StartNew(); start.Set(); Task.WaitAll(tasks); wall.Stop();
            process.Refresh();
            var samples = tasks.SelectMany(t=>t.Result).ToArray(); double[] times = samples.Select(s=>s.Milliseconds).Order().ToArray();
            double Quantile(double p) => times[Math.Clamp((int)Math.Ceiling(times.Length*p)-1,0,times.Length-1)];
            BenchReport report = new() { Precision=precision,ModelSha256=sha,Input=workload.Item1,InputSha256=Convert.ToHexStringLower(SHA256.HashData(System.Text.Encoding.UTF8.GetBytes(workload.Item2))),RequestedMode=mode.ToString(),ActualMode=model.Kernels.Mode.ToString(),Fma=model.Kernels.UsesFma,Workers=workers,CpuPermits=permits,WarmupPerWorker=warmup,RepetitionsPerWorker=repetitions,P50Ms=Quantile(.5),P95Ms=Quantile(.95),P99Ms=Quantile(.99),ThroughputPerSecond=samples.Length/wall.Elapsed.TotalSeconds,ManagedAllocatedBytesPerRun=samples.Average(s=>s.AllocatedBytes),ModelReservedBytes=model.ControlledBytes,LedgerWithSessionsBytes=ledger,ArenaPayloadBytes=BertBuffers.CapacityBytes,SessionReservedBytes=model.Descriptor.EstimatedSessionWorkspaceBytes!.Value,WorkingSetBefore=wsBefore,WorkingSetAfter=process.WorkingSet64,PeakWorkingSet=process.PeakWorkingSet64,Runtime=RuntimeInformation.FrameworkDescription,Os=RuntimeInformation.OSDescription,Architecture=RuntimeInformation.ProcessArchitecture.ToString(),Cpu=Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER")??"unknown",LogicalProcessors=Environment.ProcessorCount,Samples=samples };
            context.Output.WriteLine(JsonSerializer.Serialize(report,BenchJsonContext.Default.BenchReport));
            model.Dispose();
            if (loader.Budget.ReservedBytes!=0 || loader.Budget.ActiveSessions!=0) throw new InvalidDataException("Benchmark ledger leak");
        }
    }
}
internal sealed class BenchSample { public double Milliseconds { get; set; } public long AllocatedBytes { get; set; } }
internal sealed class BenchReport
{
    public string Precision { get; set; }=""; public string ModelSha256 { get; set; }=""; public string Input { get; set; }=""; public string InputSha256 { get; set; }=""; public string RequestedMode { get; set; }=""; public string ActualMode { get; set; }=""; public string Runtime { get; set; }=""; public string Os { get; set; }=""; public string Architecture { get; set; }=""; public string Cpu { get; set; }="";
    public int Workers { get; set; } public int CpuPermits { get; set; } public int WarmupPerWorker { get; set; } public int RepetitionsPerWorker { get; set; } public int LogicalProcessors { get; set; }
    public bool Fma { get; set; } public double P50Ms { get; set; } public double P95Ms { get; set; } public double P99Ms { get; set; } public double ThroughputPerSecond { get; set; } public double ManagedAllocatedBytesPerRun { get; set; }
    public long ModelReservedBytes { get; set; } public long LedgerWithSessionsBytes { get; set; } public int ArenaPayloadBytes { get; set; } public ulong SessionReservedBytes { get; set; } public long WorkingSetBefore { get; set; } public long WorkingSetAfter { get; set; } public long PeakWorkingSet { get; set; }
    public BenchSample[] Samples { get; set; }=[];
}
[JsonSourceGenerationOptions(PropertyNamingPolicy=JsonKnownNamingPolicy.SnakeCaseLower)]
[JsonSerializable(typeof(BenchReport))]
internal partial class BenchJsonContext : JsonSerializerContext;
