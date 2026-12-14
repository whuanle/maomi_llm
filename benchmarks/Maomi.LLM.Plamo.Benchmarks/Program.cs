using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

try
{
    if(args.Length is <2 or >3)throw new ArgumentException("model.safetensors fresh-output-directory [warm-iterations>=3]");
    int warm=args.Length==3?int.Parse(args[2],System.Globalization.CultureInfo.InvariantCulture):3;
    if(warm<3)throw new ArgumentOutOfRangeException(nameof(warm));
    string output=Path.GetFullPath(args[1]);if(Directory.Exists(output))throw new IOException("Fresh output required");Directory.CreateDirectory(output);
    string modelPath=Path.GetFullPath(args[0]);
    long before=GC.GetTotalAllocatedBytes(true);var clock=Stopwatch.StartNew();
    var loader=new ModelLoader(new(){ExpectedModelSha256="2443d2d7ce62aa0353f692e42bc128e72596cda3d99cabb9afbf2b9b0ac698fc",MaxControlledBytes=6L*1024*1024*1024},adapters:new ModelAdapterRegistry(PlamoTranslationRuntime.Adapter));
    var owner=loader.Load(modelPath);clock.Stop();
    var checkpoints=new JsonArray();
    JsonObject Memory(string phase)=>new(){["phase"]=phase,["controlledBytes"]=loader.Budget.ReservedBytes,["controlledHighWaterBytes"]=loader.Budget.HighWaterBytes,["activeSessions"]=loader.Budget.ActiveSessions,["workingSetBytes"]=Environment.WorkingSet,["managedHeapBytes"]=GC.GetTotalMemory(false)};
    checkpoints.Add((JsonNode)Memory("loaded"));
    var report=new JsonObject{["schema"]="plamo-standalone-benchmark-v1",["sharedCpuLoad"]=true,["loadIncludesFullModelSHA256"]=true,["loadSeconds"]=clock.Elapsed.TotalSeconds,["loadProcessAllocatedBytes"]=GC.GetTotalAllocatedBytes(true)-before,
        ["modelPath"]=modelPath,["modelBytes"]=new FileInfo(modelPath).Length,["modelSha256"]="2443d2d7ce62aa0353f692e42bc128e72596cda3d99cabb9afbf2b9b0ac698fc",
        ["framework"]=RuntimeInformation.FrameworkDescription,["os"]=RuntimeInformation.OSDescription,["architecture"]=RuntimeInformation.ProcessArchitecture.ToString(),["dynamicCodeSupported"]=RuntimeFeature.IsDynamicCodeSupported,["avx2"]=Avx2.IsSupported,["fma"]=Fma.IsSupported,["kernelMode"]=owner.Kernels.Mode.ToString(),["usesFma"]=owner.Kernels.UsesFma,
        ["cpu"]=Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER"),["logicalProcessors"]=Environment.ProcessorCount,["processPath"]=Environment.ProcessPath,
        ["timingScope"]="End-to-end includes Submit/reset, prefill, all generated samples including EOS, publication, Core commit, output and stream consumption. Inter-sample window is observed event1 to final sampled-ID event, excludes prefill and publication but includes scheduling; it is not kernel-only timing.",
        ["cacheCaveat"]="Full SHA during load warms the filesystem cache. Shared CPU activity and no original native baseline preclude isolated capacity or stable speedup claims."};
    before=GC.GetTotalAllocatedBytes(true);clock.Restart();
    var runtime=owner.CreateInferenceRuntime(new(){WorkerCount=1,MaxSessions=1,MaxQueuedTasks=0,StreamBufferCapacity=64,MaxTerminalRecords=2});
    var session=runtime.CreatePlamoTranslationSession(owner);clock.Stop();
    report["runtimeAndSessionCreationSeconds"]=clock.Elapsed.TotalSeconds;report["sessionCreationProcessAllocatedBytes"]=GC.GetTotalAllocatedBytes(true)-before;
    checkpoints.Add((JsonNode)Memory("session-created"));
    var runs=new JsonArray();
    try
    {
        for(int iteration=0;iteration<=warm;iteration++)
        {
            before=GC.GetTotalAllocatedBytes(true);clock.Restart();double first=0,last=0;int samples=0;
            var task=session.Submit(new("Hello, world!"),new(){Streaming=true,RequestId="benchmark-"+iteration});
            await foreach(var ev in task.Events.ConfigureAwait(false))if(!ev.IsTerminal){if(samples==0)first=clock.Elapsed.TotalSeconds;last=clock.Elapsed.TotalSeconds;samples++;}
            var result=await task.Completion.ConfigureAwait(false);clock.Stop();
            if(result.Status!=InferenceTaskStatus.Completed||result.Output is null)throw new InvalidDataException("Benchmark inference failed "+result.Error);
            var value=result.Output;
            if(value.Text!="你好，世界！"||!value.GeneratedTokenIds.SequenceEqual(new[]{53901,51145,50017,50358,50007,16})||samples!=6)throw new InvalidDataException("Benchmark real output mismatch");
            var run=new JsonObject{["iteration"]=iteration,["phase"]=iteration==0?"first":"warm",["seconds"]=clock.Elapsed.TotalSeconds,["processAllocatedBytes"]=GC.GetTotalAllocatedBytes(true)-before,
                ["firstSampleSeconds"]=first,["lastSampleSeconds"]=last,["generatedTokensPerSecondEndToEndIncludingEos"]=value.GeneratedTokenCount/clock.Elapsed.TotalSeconds,["subsequentSampleTokensPerSecondObservedWindow"]=(samples-1)/(last-first),
                ["output"]=value.Text,["tokenIds"]=new JsonArray(value.TokenIds.Select(x=>(JsonNode?)JsonValue.Create(x)).ToArray()),["generatedTokenIds"]=new JsonArray(value.GeneratedTokenIds.Select(x=>(JsonNode?)JsonValue.Create(x)).ToArray()),
                ["sourceTokenCount"]=value.SourceTokenCount,["inputCount"]=value.InputTokenCount,["generatedCount"]=value.GeneratedTokenCount,["cacheCount"]=value.CacheCount,["forcedEosProcessorApplied"]=value.ForcedEos};
            runs.Add((JsonNode)run);checkpoints.Add((JsonNode)Memory("iteration-"+iteration));
            File.AppendAllText(Path.Combine(output,"runs.jsonl"),run.ToJsonString()+Environment.NewLine);
            Console.WriteLine($"{(iteration==0?"first":"warm")} {iteration} {clock.Elapsed.TotalSeconds:F4}s {value.GeneratedTokenCount/clock.Elapsed.TotalSeconds:F3} generated tok/s includingEOS");
        }
    }
    finally{await runtime.DisposeAsync().ConfigureAwait(false);owner.Dispose();}
    checkpoints.Add((JsonNode)Memory("all-disposed"));
    if(loader.Budget.ReservedBytes!=0||loader.Budget.ActiveSessions!=0||runtime.ActiveTaskCount!=0||runtime.SessionCount!=0)throw new InvalidDataException("Benchmark final resource ledger notzero");
    report["runs"]=runs;report["memoryCheckpoints"]=checkpoints;report["warmIterations"]=warm;report["controlledHighWaterBytes"]=loader.Budget.HighWaterBytes;report["finalControlledBytes"]=loader.Budget.ReservedBytes;report["finalActiveSessions"]=loader.Budget.ActiveSessions;report["status"]="PASS";
    File.WriteAllText(Path.Combine(output,"result.json"),report.ToJsonString(new JsonSerializerOptions{WriteIndented=true}));
    return 0;
}
catch(Exception ex){Console.Error.WriteLine(ex);return 1;}
