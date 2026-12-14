using System.Collections;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

static partial class Suite
{
    internal static void Network(string export, string references, string evidence, bool parallel)
    {
        Directory.CreateDirectory(evidence);
        try { NetworkBody(export, references, evidence, parallel); }
        catch (Exception ex) { File.WriteAllText(Path.Combine(evidence, "failure.txt"), ex.ToString()); throw; }
    }
    private static void NetworkBody(string export, string references, string evidence, bool parallel)
    {
        VerifyIdentity(Path.Combine(references, "task1-release-v2.json"), "48ecb5269a3afca64069ec257bb274e05acf80759191936bffb51d63be10f4f3");
        VerifyIdentity(Path.Combine(references, "tokenizer/evidence-index.json"), "69c250ad1b70061e6e437390b67e4caa01bc8674645ac6c23e1c90b7d9ddecad");
        VerifyIdentity(Path.Combine(references, "reference-v1/index.json"), "5490cb20b2263243b1c3ebe34520c8b3b1d7d92939dfb4e1b66c5322ed840ff8");
        using var index = Read(Path.Combine(references, "reference-v1"), "index.json");
        foreach (var entry in index.RootElement.GetProperty("files").EnumerateObject()) VerifyFile(Path.Combine(references,"reference-v1",entry.Name), entry.Value);
        var loader = Loader(PlamoProfile.ModelDigest, permits: parallel ? 4 : 1);
        var owner = loader.Load(Path.Combine(export, "model.safetensors"));
        try
        {
            var trace = new NumericTrace(Path.Combine(references, "reference-v1"), evidence);
            Check.Equal(0, new PlamoTranslationSessionOptions().RetainedKvBlocks, "default KV retention");
            Check.Throws<ArgumentOutOfRangeException>(() => owner.CreatePlamoTranslationSession(new() { RetainedKvBlocks = -1 }),
                "negative KV retention rejected before session admission");
            using var session = PlamoTranslationSession.Create(owner, new() { RetainedKvBlocks = parallel ? 2 : 0 }, trace);
            var clock = Stopwatch.StartNew();
            var hello = session.Run(new("Hello, world!"));
            Check.Equal("你好，世界！", hello.Text, "Hello text");
            Check.Sequence(new[] {53901,51145,50017,50358,50007,16}, hello.GeneratedTokenIds, "Hello full sequence");
            Check.Equal(30, hello.CacheCount, "Hello no sampled EOS in KV");
            Check.Equal(4, hello.SourceTokenCount, "Hello source count"); Check.Equal(25, hello.InputTokenCount, "Hello prompt count");
            Check.True(!hello.ForcedEos, "natural16 stop");
            trace.Finish();
            if (parallel && owner.Kernels.UsesFma)
                Check.Equal(true, loader.CpuScheduler.HighWaterCompute is > 1 and <= 4, "parallel execution within CPU budget");
            Check.Equal(0, loader.CpuScheduler.ActiveCompute, "helpers joined");
            Check.True(hello.TokenIds is not ICollection && hello.TokenIds is not IList<int>, "snapshot cannot expose SyncRoot or write");
            Console.WriteLine($"PASS all133 numeric arrays + Hello full output, {clock.Elapsed.TotalSeconds:F2}s");
            using var predictions = Read(Path.Combine(references, "reference-v1"), "predictions.json");
            var results = new JsonArray { Output("hello", hello, clock.Elapsed.TotalSeconds) };
            // Initial complete sequences: FLORES0001 and three different multilingual directions.
            foreach (var row in predictions.RootElement.GetProperty("translations").EnumerateArray().Take(1)
                .Concat(predictions.RootElement.GetProperty("multilingualParityOnly").EnumerateArray().Take(3)))
            {
                clock.Restart();
                var result = session.Run(new(Text(row,"source"), row.GetProperty("sourceLanguage").GetString(), Text(row,"targetLanguage")));
                string id=row.TryGetProperty("id",out var rowId)?rowId.GetString()!:Text(row,"sourceLanguage")+"-"+Text(row,"targetLanguage");
                Check.Sequence(Ids(row,"tokenIds"), result.TokenIds, "complete sequence " + id);
                Check.Equal(Text(row,"output"),result.Text,"complete output " + id);
                Check.Equal(row.GetProperty("sourceTokenCount").GetInt32(),result.SourceTokenCount,"source count");
                Check.Equal(row.GetProperty("inputCount").GetInt32(),result.InputTokenCount,"input count");
                Check.Equal(row.GetProperty("cacheCount").GetInt32(),result.CacheCount,"cache count");
                Check.Equal(row.GetProperty("forcedEosProcessorApplied").GetBoolean(),result.ForcedEos,"forced flag");
                results.Add(Output(id,result,clock.Elapsed.TotalSeconds));
                Console.WriteLine($"PASS complete {id} {result.GeneratedTokenCount} tokens {clock.Elapsed.TotalSeconds:F2}s");
            }
            using (var limited = owner.CreatePlamoTranslationSession(new() { MaxNewTokens=1 }))
            {
                var result=limited.Run(new("Hello, world!"));
                Check.Sequence(new[]{1},result.GeneratedTokenIds,"forcedEOS max1"); Check.Equal("",result.Text,"forcedEOS decode");
                Check.True(result.ForcedEos && result.ReachedTokenLimit,"forced processor recorded"); Check.Equal(25,result.CacheCount,"forced last not forwarded");
                results.Add(Output("forced-limit-one",result,0));
            }
            CoreContracts(owner);
            owner.Dispose();
            var callerContext=SynchronizationContext.Current;
            try
            {
                SynchronizationContext.SetSynchronizationContext(new RejectingSynchronizationContext());
                var afterOwnerClose = session.Run(new("Hello, world!"));
                Check.Equal("你好，世界！", afterOwnerClose.Text, "existing Core lease survives owner closing");
                session.Dispose();
                Check.True(SynchronizationContext.Current is RejectingSynchronizationContext,"sync shutdown restores caller context");
            }
            finally { SynchronizationContext.SetSynchronizationContext(callerContext); }
            Check.Equal("你好，世界！",hello.Text,"output survives cleanup");
            Check.Sequence(new[] {53901,51145,50017,50358,50007,16},hello.GeneratedTokenIds,"owned tokens survive cleanup");
            Check.Equal(0L,loader.Budget.ReservedBytes,"all controlled bytes released");
            File.WriteAllText(Path.Combine(evidence,"outputs.json"),results.ToJsonString(new JsonSerializerOptions{WriteIndented=true}));
            File.WriteAllText(Path.Combine(evidence,"result.json"),new JsonObject{["status"]="PASS",["numericArrays"]=133,["workspaceBytes"]=PlamoBuffers.Bytes,["operationStateBytes"]=32L*1024*1024,["outputs"]=results.Count,["coreContracts"]="PASS",["scope"]="Task3; full60/scalar/AOT/capacity/concurrency/race/benchmark belong Task4"}.ToJsonString());
        }
        finally { owner.Dispose(); }
    }
    private static JsonNode Output(string id, PlamoTranslationResult result, double seconds) => new JsonObject()
    {
        ["id"]=id,["output"]=result.Text,["tokens"]=new JsonArray(result.GeneratedTokenIds.Select(x=>(JsonNode?)JsonValue.Create(x)).ToArray()),["seconds"]=seconds
    };
    private sealed class RejectingSynchronizationContext:SynchronizationContext
    { public override void Post(SendOrPostCallback callback,object? state)=>throw new InvalidOperationException("No caller-context continuation is allowed."); }
    private static void CoreContracts(LoadedModel owner)
    {
        Check.Equal(0,PlamoTranslationProgram.Select(new float[]{2,2,1},default),"argmax lowest tie");
        Check.Equal(2,PlamoTranslationProgram.Select(new float[]{0,0,3},default),"legacy EOS2 remains selectable");
        var program=new PlamoTranslationProgram(owner,new(){MaxNewTokens=1});
        using var held=new ManualResetEventSlim(); using var entered=new ManualResetEventSlim();
        // Block only a test callback, never a nested task or a consumer inside production code.
        var blocker=new ContractTrace(entered,held);
        var blockedProgram=new PlamoTranslationProgram(owner,new(){MaxNewTokens=1},blocker);
        var runtime=owner.CreateInferenceRuntime(new(){MaxSessions=2,MaxQueuedTasks=1,MaxTerminalRecords=8});
        try
        {
            var session=new PlamoTranslationInferenceSession(runtime,owner,blockedProgram,null);
            var before=session.Snapshot;
            var task=session.Submit(new("Hello, world!"),new(){ExpectedRevision=before.Revision,RequestId="basic-core"});
            Check.True(entered.Wait(TimeSpan.FromSeconds(30)),"worker entered prefill");
            var busy=session.Snapshot;
            Check.ThrowsEngine(EngineError.SessionBusy,()=>session.Submit(new("Hello")),"busy before reset");
            Check.Equal(busy.SequenceId,session.Snapshot.SequenceId,"busy cannot reset");
            task.Cancel(); held.Set();
            Check.Equal(InferenceTaskStatus.Cancelled,task.Completion.GetAwaiter().GetResult().Status,"cancel rollback");
            Check.Equal(0,session.Snapshot.CachedTokenCount,"cancelled KV rollback");
            var idle=session.Snapshot;
            Check.ThrowsEngine(EngineError.StaleSessionRevision,()=>session.Submit(new("Hello"),new(){ExpectedRevision=idle.Revision-1}),"stale before reset");
            Check.Equal(idle.SequenceId,session.Snapshot.SequenceId,"stale cannot reset");
            var invalid=session.Submit(new(" "));
            Check.Equal(InferenceTaskStatus.Failed,invalid.Completion.GetAwaiter().GetResult().Status,"invalid request is admitted then rejected");
            Check.Equal(0,session.Snapshot.CachedTokenCount,"argument failure clean");
            var retry=session.Submit(new("Hello, world!"));
            Check.Equal(InferenceTaskStatus.Completed,retry.Completion.GetAwaiter().GetResult().Status,"retry clean after cancellation/failure");
            Check.True(retry.TaskId!=task.TaskId && retry.Snapshot.SequenceId!=task.Snapshot.SequenceId,"Core identities independent");
            session.DisposeAsync().AsTask().GetAwaiter().GetResult();
            var manual=runtime.CreateSession(owner,PlamoTranslationRuntime.Adapter,program,new()
            { KvCacheLayout=new(16,1,128,512,Maomi.LLM.Runtime.State.KvCacheElementType.Float32) });
            var first=manual.Submit(new("Hello, world!"),new(){Streaming=true,RequestId="streamed-id"});
            var events=ReadEvents(first).GetAwaiter().GetResult();
            Check.Equal(InferenceTaskStatus.Completed,first.Completion.GetAwaiter().GetResult().Status,"manual Core program complete");
            Check.Sequence(new[]{"1"},events.Where(x=>x.Delta is not null).Select(x=>x.Delta!),"decimal ID streaming");
            Check.Equal(1,events.Count(x=>x.IsTerminal),"one Core terminal event");
            Check.True(events.All(x=>x.TaskId==first.TaskId && x.SessionId==first.Snapshot.SessionId && x.SequenceId==first.Snapshot.SequenceId),"Core stream identities");
            int committed=manual.Snapshot.CachedTokenCount;
            var nonempty=manual.Submit(new("Hello"));
            Check.Equal(InferenceTaskStatus.Failed,nonempty.Completion.GetAwaiter().GetResult().Status,"manual requires empty sequence");
            Check.Equal(committed,manual.Snapshot.CachedTokenCount,"manual rejection preserves committed cache");
            manual.DisposeAsync().AsTask().GetAwaiter().GetResult();
            using var cancelled=new CancellationTokenSource();
            var cancelProgram=new PlamoTranslationProgram(owner,new(){MaxNewTokens=1},new AfterForwardCancelTrace(cancelled));
            var cancelling=new PlamoTranslationInferenceSession(runtime,owner,cancelProgram,null);
            var afterForward=cancelling.Submit(new("Hello, world!"),cancellationToken:cancelled.Token);
            Check.Equal(InferenceTaskStatus.Cancelled,afterForward.Completion.GetAwaiter().GetResult().Status,"cancel after all layers and AdvanceTo");
            Check.Equal(0,cancelling.Snapshot.CachedTokenCount,"full forwarded uncommitted tail rolled back");
            cancelling.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
        finally { held.Set(); runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        Console.WriteLine("PASS Core basic busy/stale/cancel/rollback/argument/retry/identity/stream/manual-empty/cleanup contracts");
    }
    private static async Task<List<InferenceEvent>> ReadEvents(InferenceTask<PlamoTranslationResult> task)
    { var events=new List<InferenceEvent>(); await foreach(var item in task.Events.ConfigureAwait(false))events.Add(item);return events; }
    private sealed class AfterForwardCancelTrace(CancellationTokenSource cancellation):IPlamoTrace
    { public void Checkpoint(PlamoCheckpoint checkpoint,int index){if(checkpoint==PlamoCheckpoint.AfterForward)cancellation.Cancel();} }
    private sealed class ContractTrace(ManualResetEventSlim entered,ManualResetEventSlim held):IPlamoTrace
    {
        public void Checkpoint(PlamoCheckpoint checkpoint,int index)
        { if(checkpoint==PlamoCheckpoint.BeforePrefill){entered.Set(); if(!held.Wait(TimeSpan.FromSeconds(30)))throw new TimeoutException("test blocker");} }
    }
    private sealed class NumericTrace:IPlamoTrace
    {
        private readonly string _root,_evidence;
        private readonly Dictionary<string,JsonElement> _specs;
        private readonly Dictionary<string,double> _maxima=new();
        private readonly List<string> _violations=new();
        private float[]? _cached; private bool _finished;
        private int[]? _prompt; private readonly List<(string Stage,int Count)> _steps=new();
        public bool CaptureValues=>!_finished;
        internal NumericTrace(string root,string evidence)
        {
            _root=root;_evidence=evidence;
            using var doc=Read(root,"numerics.json");
            _specs=doc.RootElement.GetProperty("checkpoints").EnumerateObject().ToDictionary(x=>x.Name,x=>x.Value.Clone());
            Check.Equal(133,_specs.Count,"frozen full-array inventory");
        }
        public void Values(string name,ReadOnlySpan<float> values)
        {
            if(_finished)return;
            if(name=="diagnostic.cached.logits"){_cached=values.ToArray();return;}
            if(name=="fullPrefix.second.logits")
            {
                Check.True(_cached is not null,"cached logit captured");
                double delta=0;for(int i=0;i<values.Length;i++)delta=Math.Max(delta,Math.Abs((double)values[i]-_cached![i]));
                File.WriteAllText(Path.Combine(_evidence,"cached-full-prefix.json"),new JsonObject{["maxAbs"]=delta,["gate"]=.003,["sourceMaxAbs"]=2.4318695068359375e-5}.ToJsonString());
                Check.True(delta<=.003,"cached/fullprefix fixed gate");
            }
            if(!_specs.TryGetValue(name,out var spec))return;
            VerifyFile(Path.Combine(_root,Text(spec,"file")),spec);
            var expected=MemoryMarshal.Cast<byte,float>(File.ReadAllBytes(Path.Combine(_root,Text(spec,"file")))).ToArray();
            Check.Equal(expected.Length,values.Length,"full numeric extent "+name);
            // q_norm hooks are [1,16,T,128], whereas native Q is [T,16,128]. Head=1 K/cache is identical.
            bool transpose=name.Contains(".mixer.q_norm.",StringComparison.Ordinal);
            int rows=transpose?spec.GetProperty("shape")[2].GetInt32():0;
            double max=0;
            for(int i=0;i<values.Length;i++)
            {
                int index=transpose?((i/128%16)*rows+i/(16*128))*128+i%128:i;
                if(!float.IsFinite(values[i]))throw new Exception("nonfinite "+name);
                max=Math.Max(max,Math.Abs((double)values[i]-expected[index]));
            }
            _maxima[name]=max;
            File.WriteAllText(Path.Combine(_evidence,"numeric-maxima.json"),new JsonObject(_maxima.Select(x=>new KeyValuePair<string,JsonNode?>(x.Key,JsonValue.Create(x.Value)))).ToJsonString(new JsonSerializerOptions{WriteIndented=true}));
            if(max>.003)_violations.Add($"{name}: {max:R}");
        }
        public void Tokens(ReadOnlySpan<int> ids){if(!_finished)_prompt=ids.ToArray();}
        public void CachedInputs(ReadOnlySpan<int> ids)
        {
            if(_finished)return;
            Check.Sequence(_prompt!.Concat(new[]{53901,51145,50017,50358,50007}),ids.ToArray(),"actual forwarded IDs exclude sampled terminal16");
        }
        public void Step(InferenceTaskId taskId,string stage,int cacheCount){if(!_finished)_steps.Add((stage,cacheCount));}
        internal void Finish()
        {
            Check.Sequence(_specs.Keys.Order(),_maxima.Keys.Order(),"all133 checkpoint names observed");
            Check.Sequence(new[]{25,26,27,28,29,30},_steps.Select(x=>x.Count),"yield after every complete decoder forward");
            File.WriteAllText(Path.Combine(_evidence,"numeric-summary.json"),new JsonObject{["count"]=_maxima.Count,["maxAbs"]=_maxima.Values.Max(),["gate"]=.003,["transposition"]="source Q [1,16,T,128] -> native [T,16,128]",["steps"]=new JsonArray(_steps.Select(x=>(JsonNode?)new JsonObject{["stage"]=x.Stage,["cacheCount"]=x.Count}).ToArray())}.ToJsonString(new JsonSerializerOptions{WriteIndented=true}));
            Check.True(_violations.Count==0,"frozen ABS .003 violations: "+string.Join("; ",_violations));
            _finished=true;
        }
    }
}


