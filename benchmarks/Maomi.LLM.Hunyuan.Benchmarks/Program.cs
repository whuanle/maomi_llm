using System.Diagnostics;
using System.Globalization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;
Console.OutputEncoding = System.Text.Encoding.UTF8;
const string sha="487d821908d88bb41a4c940cd4695b791ecd92430b0600a1a3a0dcf321266cbb";
if (args is ["--kernels" or "--scaling", ..])
{
    CpuScaling.Run(args, sha).GetAwaiter().GetResult();
    return 0;
}
if(args.Length!=2 || !int.TryParse(args[1],out int warm) || warm<3) throw new ArgumentException("Supply real export directory and >=3 warm iterations.");
var loader=new ModelLoader(new(){MaxControlledBytes=6L<<30,ExpectedModelSha256=sha},adapters:new ModelAdapterRegistry(HunyuanTranslationRuntime.Adapter));
var b=loader.Budget;
Console.WriteLine("cpu_load=shared filesystem_cache=warmed_by_prior_integrity_checks managed_allocations=process_wide generated_rate_includes_eos=true source_precision=BF16_mapped_F32_activations no_isolated_capacity_or_stable_speedup_claim=true");
long allocated=GC.GetTotalAllocatedBytes(true); long start=Stopwatch.GetTimestamp();
using(var model=loader.Load(Path.Combine(args[0],"model.safetensors")))
{
    Print("load_including_full_sha256",start,allocated,b.ReservedBytes,b.HighWaterBytes);
    Console.WriteLine($"sha256={sha} kernels={model.Kernels.Mode} fma={model.Kernels.UsesFma}");
    allocated=GC.GetTotalAllocatedBytes(true);start=Stopwatch.GetTimestamp();
    var runtime = model.CreateInferenceRuntime(new());
    var session=runtime.CreateHunyuanTranslationSession(model);
    try
    {
        Print("session_creation_including_private_runtime",start,allocated,b.ReservedBytes,b.HighWaterBytes);
        for(int i=0;i<=warm;i++)
        {
            allocated=GC.GetTotalAllocatedBytes(true);start=Stopwatch.GetTimestamp();
            var done=session.Submit(new("Hello, world!")).Completion.GetAwaiter().GetResult();
            if(done.Status!=Maomi.LLM.Runtime.Inference.InferenceTaskStatus.Completed) throw new InvalidOperationException(done.Error?.Message);
            var r=done.Output!;double ms=Stopwatch.GetElapsedTime(start).TotalMilliseconds;
            if(r.Text!="你好，世界！" || !r.GeneratedTokenIds.SequenceEqual(new[]{17687,270,3042,2853,120020}) || r.ForcedEos) throw new InvalidDataException("Benchmark exact output mismatch.");
            Console.WriteLine($"phase={(i==0?"first":"warm")} iteration={i} latency_ms={ms:F3} generated={r.GeneratedTokenCount} generated_tokens_per_s={1000*r.GeneratedTokenCount/ms:F6} process_managed_allocated={GC.GetTotalAllocatedBytes(true)-allocated} controlled_current={b.ReservedBytes} controlled_high_water={b.HighWaterBytes} active_tasks={runtime.ActiveTaskCount} retained_inputs={runtime.RetainedInputBytes} session_cache={session.Snapshot.CachedTokenCount} input={r.InputTokenCount} source={r.SourceTokenCount} cache={r.CacheCount} ids=[{string.Join(',',r.TokenIds)}] text={r.Text}");
        }
    }
    finally {session.DisposeAsync().AsTask().GetAwaiter().GetResult();runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();}
}
if(b.ReservedBytes!=0 || b.ActiveSessions!=0 || b.CpuScheduler.ActiveCompute!=0 || b.CpuScheduler.QueuedOperations!=0)throw new InvalidOperationException("Final resources outstanding.");
Console.WriteLine($"controlled_high_water={b.HighWaterBytes} final_reserved=0 final_sessions=0 final_active_cpu=0 final_queued_cpu=0");b.CpuScheduler.Dispose();return 0;
static void Print(string phase,long start,long bytes,long current,long peak)=>Console.WriteLine($"phase={phase} latency_ms={Stopwatch.GetElapsedTime(start).TotalMilliseconds:F3} process_managed_allocated={GC.GetTotalAllocatedBytes(true)-bytes} controlled_current={current} controlled_high_water={peak}");
