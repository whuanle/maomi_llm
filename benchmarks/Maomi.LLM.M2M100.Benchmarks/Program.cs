using System.Diagnostics;
using System.Globalization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Console.OutputEncoding = System.Text.Encoding.UTF8;
if (args.Length != 2 || !int.TryParse(args[1], out int warmCount) || warmCount < 1)
{
    Console.Error.WriteLine("Usage: Maomi.LLM.M2M100.Benchmarks <models-root> <warm-iterations>");
    return 2;
}
foreach (var (profile, digest, ids, expectedText) in new[]
{
    ("m2m100-418m","d968a61d41cf0367478c16e2f743df5434b8674c73e9c4401ab37fd8c9948771", new[] { 2,128102,22,3051,4,7052,30,2 }, "好,世界!"),
    ("small100","e98a0e0faa43836a6fe97b90fe17e4135b9f15d60c7c08275cf4e456ac073a3d", new[] { 2,22,11961,3051,4,7052,30,2 }, "您好,世界!")
})
{
    var loader = new ModelLoader(new() { MaxControlledBytes = 3L << 30, ExpectedModelSha256 = digest },
        adapters: new ModelAdapterRegistry(M2M100TranslationRuntime.Adapter));
    var budget = loader.Budget;
    var request = new M2M100TranslationRequest("Hello, world!");
    Console.WriteLine($"profile={profile} cpu_load=shared generated_rate_includes_eos=true excludes_decoder_start=true");
    long allocated = GC.GetTotalAllocatedBytes(true);
    var start = Stopwatch.GetTimestamp();
    using (var model = loader.Load(Path.Combine(args[0], profile, "maomi-m2m100-f32", "model.safetensors")))
    {
        var load = Measure(start, allocated);
        Console.WriteLine($"load_including_full_sha256_ms={load.Ms:F3} process_managed_allocated={load.Bytes} kernels={model.Kernels.Mode} fma={model.Kernels.UsesFma} sha256={digest}");
        long beforeSession = budget.ReservedBytes;
        allocated = GC.GetTotalAllocatedBytes(true);
        start = Stopwatch.GetTimestamp();
        using var session = model.CreateM2M100TranslationSession();
        var creation = Measure(start, allocated);
        Console.WriteLine($"create_session_including_private_runtime_ms={creation.Ms:F3} process_managed_allocated={creation.Bytes} controlled_delta={budget.ReservedBytes - beforeSession}");
        for (int iteration = 0; iteration <= warmCount; iteration++)
        {
            allocated = GC.GetTotalAllocatedBytes(true);
            start = Stopwatch.GetTimestamp();
            var result = session.Run(request);
            var timed = Measure(start, allocated);
            if (!result.TokenIds.SequenceEqual(ids) || result.Text != expectedText || result.ForcedEos)
                throw new InvalidDataException($"{profile} output mismatch at iteration {iteration}.");
            Console.WriteLine($"cpu_load=shared phase={(iteration == 0 ? "first" : "warm")} iteration={iteration} latency_ms={timed.Ms:F3} generated={result.GeneratedTokenCount} tokens_per_s={1000 * result.GeneratedTokenCount / timed.Ms:F4} process_managed_allocated={timed.Bytes} controlled_current={budget.ReservedBytes} controlled_high_water={budget.HighWaterBytes} source_tokens={result.SourceTokenCount} ids=[{string.Join(',',result.TokenIds)}] text={result.Text}");
        }
    }
    if (budget.ReservedBytes != 0 || budget.ActiveSessions != 0 || budget.CpuScheduler.ActiveCompute != 0 || budget.CpuScheduler.QueuedOperations != 0)
        throw new InvalidOperationException("Outstanding owned resources.");
    Console.WriteLine($"controlled_high_water={budget.HighWaterBytes} final_reserved=0 final_sessions=0 final_active_cpu=0 final_queued_cpu=0");
    budget.CpuScheduler.Dispose();
}
return 0;

static (double Ms, long Bytes) Measure(long start, long allocated)
{
    double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
    return (ms, GC.GetTotalAllocatedBytes(true) - allocated);
}
