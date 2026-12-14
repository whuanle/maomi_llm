using System.Collections;
using System.Diagnostics;
using System.Globalization;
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

try { await Consumer.Run(args); return 0; }
catch(Exception ex){Console.Error.WriteLine(ex);return 1;}

static class Consumer
{
    const string ModelSha="2443d2d7ce62aa0353f692e42bc128e72596cda3d99cabb9afbf2b9b0ac698fc";
    internal static async Task Run(string[] args)
    {
        Need(args.Length==3,"Supply model.safetensors reference root unique evidence output");
        string model=Path.GetFullPath(args[0]),references=Path.GetFullPath(args[1]),output=Path.GetFullPath(args[2]);
        Need(!Directory.Exists(output),"Fresh output required"); Directory.CreateDirectory(output);
        string index=Path.Combine(references,"reference-v1/index.json");
        Need(Hash(index)=="5490cb20b2263243b1c3ebe34520c8b3b1d7d92939dfb4e1b66c5322ed840ff8","Qualified reference index");
        var originalIndex=JsonNode.Parse(File.ReadAllBytes(index))!;
        string prediction=Path.Combine(references,"reference-v1/predictions.json");
        Need(Hash(prediction)==originalIndex["files"]!["predictions.json"]!["sha256"]!.GetValue<string>(),"Original predictions identity");
        var truth=JsonNode.Parse(File.ReadAllBytes(prediction))!;
        var loader=new ModelLoader(new(){ExpectedModelSha256=ModelSha,MaxControlledBytes=6L*1024*1024*1024},adapters:new ModelAdapterRegistry(PlamoTranslationRuntime.Adapter));
        var owner=loader.Load(model);
        var report=new JsonObject { ["schema"]="plamo-public-consumer-v1",["dynamicCodeSupported"]=RuntimeFeature.IsDynamicCodeSupported,["dynamicCodeCompiled"]=RuntimeFeature.IsDynamicCodeCompiled,
            ["framework"]=RuntimeInformation.FrameworkDescription,["os"]=RuntimeInformation.OSDescription,["architecture"]=RuntimeInformation.ProcessArchitecture.ToString(),
            ["avx"]=Avx.IsSupported,["avx2"]=Avx2.IsSupported,["fma"]=Fma.IsSupported,["kernelMode"]=owner.Kernels.Mode.ToString(),["usesFma"]=owner.Kernels.UsesFma,
            ["processPath"]=Environment.ProcessPath,["processSha256"]=Hash(Environment.ProcessPath!),["coreAssembly"]=Identity(Path.Combine(AppContext.BaseDirectory,"Maomi.LLM.Runtime.dll")),["familyAssembly"]=Identity(Path.Combine(AppContext.BaseDirectory,"Maomi.LLM.Runtime.Translation.Plamo.dll")),
            ["corelib"]=Identity(Path.Combine(RuntimeEnvironment.GetRuntimeDirectory(),"System.Private.CoreLib.dll")),["runtimeDirectory"]=RuntimeEnvironment.GetRuntimeDirectory(),["modelSha256"]=ModelSha,["sharedCpuLoad"]=true };
        var runs=new JsonArray(); int controls=0;
        var runtime=owner.CreateInferenceRuntime(new(){WorkerCount=1,MaxSessions=3,MaxQueuedTasks=2,StreamBufferCapacity=64});
        var session=runtime.CreatePlamoTranslationSession(owner,conversationId:"public-conversation");
        var limited=runtime.CreatePlamoTranslationSession(owner,new(){MaxNewTokens=1});
        PlamoTranslationResult? firstOutput=null;
        try
        {
            var row=truth["translations"]![0]!;
            var first=await Execute(session,new(row["source"]!.GetValue<string>(),row["sourceLanguage"]!.GetValue<string>(),row["targetLanguage"]!.GetValue<string>()),"flores200-devtest-0001",row);
            firstOutput=first.Output; runs.Add((JsonNode)first.Data); controls+=Mutations(first.Data,row);
            Need(firstOutput.TokenIds is not ICollection && firstOutput.TokenIds is not IList<int>,"Private owned snapshot");
            var limitedRun=await Execute(limited,new("Hello, world!"),"forced-limit-one",truth["forcedEosLimitOne"]!);
            runs.Add((JsonNode)limitedRun.Data); controls+=Mutations(limitedRun.Data,truth["forcedEosLimitOne"]!);
            var before=session.Snapshot;
            var invalid=session.Submit(new("Hello","zz","zh-hans"));
            var invalidResult=await invalid.Completion.ConfigureAwait(false);
            Need(invalidResult.Status==InferenceTaskStatus.Failed && invalidResult.Output is null && invalidResult.Error?.Kind==InferenceErrorKind.Argument,"Invalid language failure");
            Need(session.Snapshot.CachedTokenCount==0 && !session.Snapshot.Busy && before.SequenceId!=session.Snapshot.SequenceId,"Invalid language rollback after reset");
            owner.Dispose();
            bool refused=false;
            try { var refusedSession=runtime.CreatePlamoTranslationSession(owner); await refusedSession.DisposeAsync(); }
            catch(EngineException ex) when(ex.Code==EngineError.ModelClosing){refused=true;}
            Need(refused,"Closed owner rejects new session");
            var retry=await Execute(session,new("Hello, world!"),"existing-lease-retry",null);
            Need(retry.Output.Text=="你好，世界！" && retry.Output.GeneratedTokenIds.SequenceEqual(new[]{53901,51145,50017,50358,50007,16}),"Existing lease remains usable");
            runs.Add((JsonNode)retry.Data);
        }
        finally { await runtime.DisposeAsync().ConfigureAwait(false); owner.Dispose(); }
        Need(firstOutput is not null && firstOutput.GeneratedTokenCount==33,"Snapshot after all teardown");
        Need(firstOutput!.Text==truth["translations"]![0]!["output"]!.GetValue<string>(),"Owned text survives subsequent run and shutdown");
        Need(firstOutput.TokenIds.SequenceEqual(Ints(truth["translations"]![0]!["tokenIds"]!)),"Owned full IDs survive shutdown");
        Need(loader.Budget.ReservedBytes==0 && loader.Budget.ActiveSessions==0 && runtime.ActiveTaskCount==0 && runtime.SessionCount==0,"All controlled resources zero");
        report["runs"]=runs; report["mutationControlsRejected"]=controls; report["invalidLanguageRollback"]=true; report["snapshotSurvivesShutdown"]=true;
        report["finalControlledBytes"]=loader.Budget.ReservedBytes;report["finalActiveSessions"]=loader.Budget.ActiveSessions;report["finalTasks"]=runtime.ActiveTaskCount;report["finalRuntimeSessions"]=runtime.SessionCount;report["status"]="PASS";
        File.WriteAllText(Path.Combine(output,"result.json"),report.ToJsonString(new JsonSerializerOptions{WriteIndented=true}));
        Console.WriteLine($"PASS public consumer DynamicCode={RuntimeFeature.IsDynamicCodeSupported} AVX2={Avx2.IsSupported} FMA={Fma.IsSupported} mutations={controls} finalBytes={loader.Budget.ReservedBytes}");
    }
    static async Task<(PlamoTranslationResult Output,JsonObject Data)> Execute(PlamoTranslationInferenceSession session,PlamoTranslationRequest request,string id,JsonNode? truth)
    {
        var before=session.Snapshot; var task=session.Submit(request,new(){ExpectedRevision=before.Revision,Streaming=true,RequestId=id});
        var admitted=task.Snapshot; var events=new JsonArray();
        await foreach(var ev in task.Events.ConfigureAwait(false))events.Add((JsonNode)new JsonObject
        { ["taskId"]=ev.TaskId.Value.ToString(),["sessionId"]=ev.SessionId.Value.ToString(),["sequenceId"]=ev.SequenceId.Value.ToString(),["eventIndex"]=ev.EventIndex,["revision"]=ev.Revision,["delta"]=ev.Delta,["terminal"]=ev.IsTerminal,["status"]=ev.Status.ToString(),["error"]=ev.Error is null?null:ev.Error.Reason.ToString() });
        var result=await task.Completion.ConfigureAwait(false); Need(result.Status==InferenceTaskStatus.Completed && result.Output is not null,"Completed output "+id);
        var value=result.Output!;
        var data=new JsonObject{["id"]=id,["taskId"]=task.TaskId.Value.ToString(),["sessionId"]=admitted.SessionId.Value.ToString(),["sequenceId"]=admitted.SequenceId.Value.ToString(),["admittedRevision"]=admitted.Revision,["finalRevision"]=task.Snapshot.Revision,
            ["modelId"]=admitted.ModelInstanceId.Value.ToString(),["requestId"]=admitted.RequestId,["status"]=result.Status.ToString(),["output"]=value.Text,["tokenIds"]=Ids(value.TokenIds),["generatedTokenIds"]=Ids(value.GeneratedTokenIds),
            ["sourceTokenCount"]=value.SourceTokenCount,["inputCount"]=value.InputTokenCount,["generatedCount"]=value.GeneratedTokenCount,["cacheCount"]=value.CacheCount,["forcedEosProcessorApplied"]=value.ForcedEos,["reachedTokenLimit"]=value.ReachedTokenLimit,["events"]=events};
        Validate(data,truth);
        Need(task.Snapshot.TaskId==task.TaskId && session.Snapshot.SequenceId==admitted.SequenceId && session.Snapshot.SessionId==admitted.SessionId,"Core owns identities");
        Need(before.SequenceId!=admitted.SequenceId && session.Snapshot.CachedTokenCount==value.CacheCount,"Independent sequence commit");
        Console.WriteLine($"PASS public {id} generated={value.GeneratedTokenCount}");
        return(value,data);
    }
    static void Validate(JsonNode node,JsonNode? truth)
    {
        var obj=node.AsObject();
        Keys(obj,"id taskId sessionId sequenceId admittedRevision finalRevision modelId requestId status output tokenIds generatedTokenIds sourceTokenCount inputCount generatedCount cacheCount forcedEosProcessorApplied reachedTokenLimit events");
        foreach(string key in new[]{"taskId","sessionId","sequenceId","modelId"})Need(Guid.TryParse(obj[key]!.GetValue<string>(),out var g)&&g!=Guid.Empty,"Valid identity "+key);
        string task=obj["taskId"]!.GetValue<string>(),session=obj["sessionId"]!.GetValue<string>(),sequence=obj["sequenceId"]!.GetValue<string>();
        Need(obj["status"]!.GetValue<string>()=="Completed","Success status");
        Need(obj["requestId"]!.GetValue<string>()==obj["id"]!.GetValue<string>(),"Request identity");
        int input=obj["inputCount"]!.GetValue<int>(),generated=obj["generatedCount"]!.GetValue<int>(),source=obj["sourceTokenCount"]!.GetValue<int>(),cache=obj["cacheCount"]!.GetValue<int>();
        Need(input is >0 and <=512 && generated is >0 and <=160 && source>0 && cache==input+generated-1,"Typed counts");
        int[] all=Ints(obj["tokenIds"]!),gen=Ints(obj["generatedTokenIds"]!);
        Need(all.Length==input+generated && gen.Length==generated && all.Skip(input).SequenceEqual(gen)&&all[0]==1&&gen[^1] is 1 or 16,"Complete ID ownership/counts");
        Need(all.All(x=>x>=0&&x<107520),"Vocabulary bounds");
        bool forced=obj["forcedEosProcessorApplied"]!.GetValue<bool>();
        Need(forced==obj["reachedTokenLimit"]!.GetValue<bool>()&&(!forced||gen[^1]==1),"Flags");
        long admitted=obj["admittedRevision"]!.GetValue<long>(),final=obj["finalRevision"]!.GetValue<long>();
        Need(admitted>=1&&final>admitted,"Revision monotonic commit");
        var events=obj["events"]!.AsArray(); Need(events.Count==generated+1,"Every sampled ID incl EOS plus one terminal");
        for(int i=0;i<events.Count;i++)
        {
            var ev=events[i]!.AsObject();Keys(ev,"taskId sessionId sequenceId eventIndex revision delta terminal status error");
            Need(ev["taskId"]!.GetValue<string>()==task&&ev["sessionId"]!.GetValue<string>()==session&&ev["sequenceId"]!.GetValue<string>()==sequence,"Event ownership");
            Need(ev["eventIndex"]!.GetValue<long>()==i,"Event index exact");
            bool terminal=ev["terminal"]!.GetValue<bool>();Need(terminal==(i==generated),"Terminal iff last");
            Need(ev["error"] is null,"No success stream error");
            Need(ev["revision"]!.GetValue<long>()==(terminal?final:admitted),"Event revision exact");
            Need(ev["status"]!.GetValue<string>()==(terminal?"Completed":"Running"),"Event status exact");
            if(terminal)Need(ev["delta"] is null,"Terminal null delta");
            else Need(ev["delta"]!.GetValue<string>()==gen[i].ToString(CultureInfo.InvariantCulture),"Decimal sampled ID");
        }
        if(truth is not null)
        {
            foreach(string key in new[]{"output","sourceTokenCount","inputCount","generatedCount","cacheCount","forcedEosProcessorApplied","tokenIds","generatedTokenIds"})Need(JsonNode.DeepEquals(obj[key],truth[key]),"Exact original "+key);
        }
    }
    static int Mutations(JsonObject positive,JsonNode truth)
    {
        var mutations=new List<Action<JsonObject>>();
        foreach(string key in positive.Select(x=>x.Key))mutations.Add(x=>x.Remove(key));
        mutations.Add(x=>x["extra"]=0);mutations.Add(x=>x["generatedCount"]="33");mutations.Add(x=>x["forcedEosProcessorApplied"]=0);mutations.Add(x=>x["output"]="mutated");
        mutations.Add(x=>x["tokenIds"]![0]=2);mutations.Add(x=>x["generatedTokenIds"]!.AsArray().RemoveAt(0));mutations.Add(x=>x["cacheCount"]=0);mutations.Add(x=>x["admittedRevision"]=0);
        mutations.Add(x=>x["events"]!.AsArray().RemoveAt(0));mutations.Add(x=>x["events"]!.AsArray().Add((JsonNode)x["events"]![0]!.DeepClone()));
        foreach(string field in positive["events"]![0]!.AsObject().Select(x=>x.Key))mutations.Add(x=>x["events"]![0]!.AsObject().Remove(field));
        mutations.Add(x=>x["events"]![0]!["extra"]=1);mutations.Add(x=>x["events"]![0]!["taskId"]=Guid.NewGuid().ToString());mutations.Add(x=>x["events"]![0]!["sessionId"]=Guid.NewGuid().ToString());
        mutations.Add(x=>x["events"]![0]!["sequenceId"]=Guid.NewGuid().ToString());mutations.Add(x=>x["events"]![0]!["eventIndex"]=1);mutations.Add(x=>x["events"]![0]!["revision"]=0);
        mutations.Add(x=>x["events"]![0]!["status"]="Completed");mutations.Add(x=>x["events"]![0]!["terminal"]=true);mutations.Add(x=>x["events"]![0]!["terminal"]=0);mutations.Add(x=>x["events"]![0]!["delta"]=0);
        mutations.Add(x=>x["events"]![0]!["delta"]="01");mutations.Add(x=>x["events"]![0]!["error"]="Cancelled");
        mutations.Add(x=>x["events"]!.AsArray()[^1]!["delta"]="1");mutations.Add(x=>x["events"]!.AsArray()[^1]!["terminal"]=false);
        int rejected=0;
        foreach(var mutate in mutations){var bad=positive.DeepClone().AsObject();mutate(bad);bool caught=false;try{Validate(bad,truth);}catch(Exception){caught=true;}Need(caught,"Mutation escaped strict validator "+rejected);rejected++;}
        return rejected;
    }
    static JsonArray Ids(IEnumerable<int> ids)=>new(ids.Select(x=>(JsonNode?)JsonValue.Create(x)).ToArray());
    static int[] Ints(JsonNode ids)=>ids.AsArray().Select(x=>x!.GetValue<int>()).ToArray();
    static void Keys(JsonObject obj,string keys)=>Need(obj.Select(x=>x.Key).Order().SequenceEqual(keys.Split(' ').Order()),"Exact schema keys");
    static void Need(bool condition,string message){if(!condition)throw new InvalidDataException(message);}
    static string Hash(string path){using var f=File.OpenRead(path);return Convert.ToHexStringLower(SHA256.HashData(f));}
    static JsonNode? Identity(string path)=>!File.Exists(path)?null:new JsonObject{["path"]=path,["bytes"]=new FileInfo(path).Length,["sha256"]=Hash(path)};
}
