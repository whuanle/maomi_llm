using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.X86;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

try
{
    if (args.Length < 2 || args.Skip(2).Any(a => a is not ("--parallel" or "--reuse")))
        throw new ArgumentException("Expected export-dir output-dir [--parallel] [--reuse]");
    int permits = args.Contains("--parallel") ? 4 : 1;
    bool reuse = args.Contains("--reuse");
    var options = new IndexTranslateTranslationSessionOptions
    {
        MaxNewTokens = 5, ReuseLinearState = reuse, RetainedKvBlocks = reuse ? 3 : 0
    };
    string output=Path.GetFullPath(args[1]);Directory.CreateDirectory(output);
    long startAlloc=GC.GetTotalAllocatedBytes(true);var wall=Stopwatch.StartNew();var watch=Stopwatch.StartNew();
    var loader=new ModelLoader(new(){MaxControlledBytes=7L*1024*1024*1024,MaxCpuConcurrency=permits},adapters:new ModelAdapterRegistry(IndexTranslateRuntime.Adapter));
    using var scheduler = loader.CpuScheduler;
    using var model=loader.Load(Path.Combine(Path.GetFullPath(args[0]),"model.safetensors"));
    double load=watch.Elapsed.TotalSeconds;long loaded=model.ControlledBytes,loadAlloc=GC.GetTotalAllocatedBytes(true)-startAlloc;
    var program = new IndexTranslateTranslationProgram(model, options);
    watch.Restart();var runtime=model.CreateInferenceRuntime(new(){WorkerCount=1,MaxSessions=1,MaxQueuedTasks=0,MaxTerminalRecords=0});
    var session=runtime.CreateIndexTranslateTranslationSession(model,options);double creation=watch.Elapsed.TotalSeconds;
    var rows=new List<BenchmarkRow>();
    for(int i=0;i<4;i++)
    {
        long before=GC.GetTotalAllocatedBytes(true);int g0=GC.CollectionCount(0),g1=GC.CollectionCount(1),g2=GC.CollectionCount(2);watch.Restart();
        var task=session.Submit(new("Hello, world!"));var complete=await task.Completion;double seconds=watch.Elapsed.TotalSeconds;
        if(complete.Status!=InferenceTaskStatus.Completed || complete.Output is not {} result || !result.GeneratedTokenIds.SequenceEqual(new[]{109266,3709,96748,6115,248044}) || result.CacheCount!=39 || !result.ForcedEos)throw new Exception("Benchmark actual output mismatch");
        using var process=Process.GetCurrentProcess();process.Refresh();
        rows.Add(new(i==0?"first":"warm"+i,seconds,result.GeneratedTokenCount,result.GeneratedTokenCount/seconds,GC.GetTotalAllocatedBytes(true)-before,GC.CollectionCount(0)-g0,GC.CollectionCount(1)-g1,GC.CollectionCount(2)-g2,process.WorkingSet64,process.PeakWorkingSet64,loader.Budget.ReservedBytes,loader.Budget.HighWaterBytes,task.Snapshot,session.Snapshot,result));
        Console.WriteLine($"actual {rows[^1].Phase} {seconds:F6}s generated-including-EOS={result.GeneratedTokenCount} rate={result.GeneratedTokenCount/seconds:F6}/s");
    }
    await session.DisposeAsync();await runtime.DisposeAsync();model.Dispose();
    if(scheduler.ActiveCompute!=0 || scheduler.QueuedOperations!=0 || scheduler.HighWaterCompute>permits || loader.Budget.ReservedBytes!=0 || loader.Budget.ActiveSessions!=0 || runtime.ActiveTaskCount!=0 || runtime.SessionCount!=0 || runtime.RetainedInputBytes!=0 || runtime.TerminalRecordCount!=0)throw new Exception("Benchmark final ledgers nonzero");
    var report=new BenchmarkReport("Four sequential Hello5 requests on a shared CPU. Loading validates the model identity and configuration. Generated length includes forced EOS. Allocations count managed bytes during the request and process sampling. Streaming is disabled.",Environment.ProcessPath!,Environment.Version.ToString(),RuntimeFeature.IsDynamicCodeSupported,Avx.IsSupported,Avx2.IsSupported,Fma.IsSupported,load,creation,loadAlloc,loaded,program.WorkspaceBytes,program.OperationStateBytes,rows.ToArray(),wall.Elapsed.TotalSeconds,loader.Budget.HighWaterBytes,loader.Budget.ReservedBytes,loader.Budget.ActiveSessions,runtime.ActiveTaskCount,runtime.SessionCount,runtime.RetainedInputBytes,runtime.TerminalRecordCount,permits,scheduler.HighWaterCompute,options.ReuseLinearState,options.RetainedKvBlocks);
    File.WriteAllText(Path.Combine(output,"benchmark.json"),JsonSerializer.Serialize(report,BenchmarkJson.Default.BenchmarkReport));Console.WriteLine("PASS actual current neural benchmark first+3warm and final all ledgers zero");return 0;
}
catch(Exception e){Console.Error.WriteLine(e);return 1;}
internal sealed record BenchmarkRow(string Phase,double Seconds,int GeneratedIncludingEos,double GeneratedPerSecond,long AllocatedBytes,int Gen0,int Gen1,int Gen2,long WorkingSetBytes,long PeakWorkingSetBytes,long ControlledBytes,long HighWaterBytes,InferenceTaskSnapshot Task,InferenceSessionSnapshot Session,IndexTranslateTranslationResult Output);
internal sealed record BenchmarkReport(string Scope,string Executable,string Runtime,bool DynamicCode,bool Avx,bool Avx2,bool Fma,double ModelLoadSeconds,double SessionCreationSeconds,long LoadAllocatedBytes,long ModelControlledBytes,long DeclaredScratchBytes,long DeclaredOperationAllowanceBytes,BenchmarkRow[] Runs,double WallSeconds,long HighWaterBytes,long FinalControlledBytes,int FinalLeases,int FinalTasks,int FinalSessions,long FinalRetainedInputBytes,int FinalTerminalRecords,int CpuPermits,int PeakCompute,bool ReuseLinearState,int RetainedKvBlocks);
[JsonSerializable(typeof(BenchmarkReport))]
internal partial class BenchmarkJson:JsonSerializerContext;
