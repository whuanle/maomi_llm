using System.Collections;
using System.Diagnostics;
using System.Globalization;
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
    string modelPath=Path.GetFullPath(args[0]),reference=Path.GetFullPath(args[1]),output=Path.GetFullPath(args[2]);Directory.CreateDirectory(output);
    var loader=new ModelLoader(new(){MaxControlledBytes=7L*1024*1024*1024},adapters:new ModelAdapterRegistry(IndexTranslateRuntime.Adapter));
    var watch=Stopwatch.StartNew();using var model=loader.Load(Path.Combine(modelPath,"model.safetensors"));double load=watch.Elapsed.TotalSeconds;CaptureModules(output,"before-neural");Console.WriteLine($"Loaded actual model DynamicCode={RuntimeFeature.IsDynamicCodeSupported},AVX={Avx.IsSupported},AVX2={Avx2.IsSupported},FMA={Fma.IsSupported}");
    var runtime=model.CreateInferenceRuntime(new(){MaxSessions=2,StreamBufferCapacity=64,MaxTerminalRecords=4,TerminalRecordTtl=TimeSpan.Zero});
    var session=runtime.CreateIndexTranslateTranslationSession(model);
    var rows=new List<ConsumerRow>();
    using(var golden=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(reference,"prediction-01.json"))))
    {
        var g=golden.RootElement;var request=new IndexTranslateTranslationRequest(g.GetProperty("source").GetString()!);
        var row=await Execute(session,request,"public-flores-0001");
        Require(row.Result.Output!.TokenIds.SequenceEqual(g.GetProperty("tokenIds").EnumerateArray().Select(x=>x.GetInt32())),"public whole20");
        Require(row.Result.Output.GeneratedTokenIds.SequenceEqual(g.GetProperty("generatedTokenIds").EnumerateArray().Select(x=>x.GetInt32())),"public generated20");
        Require(row.Result.Output.Text==g.GetProperty("output").GetString(),"public text");
        Require(!row.Result.Output.ForcedEos && !row.Result.Output.ReachedTokenLimit,"public natural EOS flags");rows.Add(row);Console.WriteLine("PASS public complete FLORES20 and exact events");
    }
    var before=session.Snapshot;var failed=await session.Submit(new("Hello","invalid-language")).Completion;
    Require(failed.Status==InferenceTaskStatus.Failed && failed.Output is null && session.Snapshot.CachedTokenCount==0,"invalid language rollback");
    Require(before.SequenceId!=session.Snapshot.SequenceId,"invalid independent reset");
    var retry=await Execute(session,new("Hello, world!"),"public-retry");Require(retry.Result.Output!.GeneratedTokenIds.SequenceEqual(new[]{109266,3709,96748,6115,248046}),"retry exact Hello");rows.Add(retry);
    await session.DisposeAsync();
    var max1=runtime.CreateIndexTranslateTranslationSession(model,new(){MaxNewTokens=1});
    var bounded=await Execute(max1,new("Hello, world!"),"public-max1");
    Require(bounded.Result.Output!.GeneratedTokenIds.SequenceEqual(new[]{248044}) && bounded.Result.Output.ForcedEos && bounded.Result.Output.ReachedTokenLimit && bounded.Result.Output.CacheCount==35,"public max1 exact");rows.Add(bounded);await max1.DisposeAsync();
    using var lease=model.CreateIndexTranslateTranslationSession(new(){MaxNewTokens=5});model.Dispose();
    bool refused=false;try{IndexTranslateCodec.Prepare(model,"Hello");}catch(EngineException e)when(e.Code==EngineError.ModelClosing){refused=true;}Require(refused,"closing owner refuses new lease");
    var saved=lease.Run(new("Hello, world!"));Require(saved.GeneratedTokenIds.SequenceEqual(new[]{109266,3709,96748,6115,248044}) && saved.ForcedEos && saved.CacheCount==39,"existing lease after owner close exact5");
    lease.Dispose();await runtime.DisposeAsync();
    Require(runtime.ActiveTaskCount==0 && runtime.SessionCount==0 && runtime.RetainedInputBytes==0 && runtime.TerminalRecordCount==0 && loader.Budget.ReservedBytes==0 && loader.Budget.ActiveSessions==0,"public final all ledgers zero");
    Require(saved.TokenIds is not ICollection && saved.GeneratedTokenIds is not ICollection && saved.Text=="你好，世界！","public immutable result after teardown");
    CaptureModules(output,"after-teardown");var report=new ConsumerReport(RuntimeFeature.IsDynamicCodeSupported,Avx.IsSupported,Avx2.IsSupported,Fma.IsSupported,Environment.Version.ToString(),Environment.ProcessPath!,load,rows.ToArray(),saved,
        runtime.ActiveTaskCount,runtime.SessionCount,runtime.RetainedInputBytes,runtime.TerminalRecordCount,loader.Budget.ReservedBytes,loader.Budget.ActiveSessions,loader.Budget.HighWaterBytes);
    File.WriteAllText(Path.Combine(output,"public-results.json"),JsonSerializer.Serialize(report,ConsumerJson.Default.ConsumerReport));
    Console.WriteLine($"PASS separate public consumer complete20, retry5, max1, existing-lease5, exact Core events, immutable outputs, final ledgers zero; DynamicCode={report.DynamicCode},AVX={report.Avx},AVX2={report.Avx2},FMA={report.Fma}");return 0;
}
catch(Exception e){Console.Error.WriteLine(e);return 1;}

static void Require(bool condition,string label){if(!condition)throw new InvalidOperationException(label);}
static void CaptureModules(string output,string phase)
{
    using var stream=File.Create(Path.Combine(output,"loaded-modules-"+phase+".json"));using var json=new Utf8JsonWriter(stream,new(){Indented=true});json.WriteStartArray();
    using var process=Process.GetCurrentProcess();foreach(ProcessModule module in process.Modules)
    {
        string path=module.FileName;using var input=File.OpenRead(path);json.WriteStartObject();json.WriteString("path",path);json.WriteNumber("bytes",input.Length);json.WriteString("sha256",Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(input)));json.WriteEndObject();
    }
    json.WriteEndArray();json.Flush();
}
static async Task<ConsumerRow> Execute(IndexTranslateTranslationInferenceSession session,IndexTranslateTranslationRequest request,string requestId)
{
    var task=session.Submit(request,new(){Streaming=true,RequestId=requestId});var submitted=task.Snapshot;var events=new List<InferenceEvent>();
    var drain=Task.Run(async()=>{await foreach(var ev in task.Events)events.Add(ev);});var result=await task.Completion;await drain;
    Require(result.Status==InferenceTaskStatus.Completed && result.Error is null,"public task completed");var final=task.Snapshot;var output=result.Output!;
    Require(task.TaskId.Value!=Guid.Empty && submitted.SessionId.Value!=Guid.Empty && submitted.SequenceId.Value!=Guid.Empty && submitted.ModelInstanceId.Value!=Guid.Empty,"public nonempty ownership");
    Require(submitted.RequestId==requestId && final.RequestId==requestId && submitted.TaskId==final.TaskId && submitted.SessionId==final.SessionId && submitted.SequenceId==final.SequenceId && submitted.ModelInstanceId==final.ModelInstanceId,"public exact task snapshot ownership");
    Require(final.Status==InferenceTaskStatus.Completed && final.Error is null && final.Revision==submitted.Revision+1,"public commit revision");
    Require(events.Count==output.GeneratedTokenCount+1,"public event count");
    for(int i=0;i<events.Count;i++)
    {
        var ev=events[i];bool terminal=i==events.Count-1;
        Require(ev.TaskId==task.TaskId && ev.SessionId==submitted.SessionId && ev.SequenceId==submitted.SequenceId && ev.EventIndex==i,"public exact event identities/index");
        Require(ev.IsTerminal==terminal && ev.Error is null && ev.Revision==(terminal?final.Revision:submitted.Revision),"public exact event terminal/revision/error");
        Require(ev.Status==(terminal?InferenceTaskStatus.Completed:InferenceTaskStatus.Running),"public exact event status");
        Require(terminal?ev.Delta is null:ev.Delta==output.GeneratedTokenIds[i].ToString(CultureInfo.InvariantCulture),"public decimal IDs/EOS/terminal null");
    }
    Require(output.GeneratedTokenIds[^1] is 248044 or 248046 && output.CacheCount==output.InputTokenCount+output.GeneratedTokenCount-1,"public final EOS/cache");
    return new(requestId,submitted,final,result,events.ToArray(),session.Snapshot);
}
internal sealed record ConsumerRow(string RequestId,InferenceTaskSnapshot Submitted,InferenceTaskSnapshot Final,InferenceResult<IndexTranslateTranslationResult> Result,InferenceEvent[] Events,InferenceSessionSnapshot Session);
internal sealed record ConsumerReport(bool DynamicCode,bool Avx,bool Avx2,bool Fma,string Runtime,string Executable,double LoadSeconds,ConsumerRow[] Rows,IndexTranslateTranslationResult SavedAfterTeardown,int FinalTasks,int FinalSessions,long FinalRetainedInput,int FinalTerminalRecords,long FinalControlledBytes,int FinalLeases,long HighWaterBytes);
[JsonSerializable(typeof(ConsumerReport))]
internal partial class ConsumerJson:JsonSerializerContext;
