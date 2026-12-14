using System.Collections.Concurrent;
using System.Text;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

static partial class Suite
{
    internal static void RuntimeAcceptance(string export,string evidence)
    {
        Directory.CreateDirectory(evidence);
        var loader=new ModelLoader(new(){ExpectedModelSha256=PlamoProfile.ModelDigest,MaxControlledBytes=6L*1024*1024*1024,MaxCpuConcurrency=2},adapters:new ModelAdapterRegistry(PlamoTranslationRuntime.Adapter));
        var owner=loader.Load(Path.Combine(export,"model.safetensors"));var gates=new JsonArray();
        void Gate(string label){gates.Add((JsonNode?)JsonValue.Create(label));Console.WriteLine("PASS "+label);File.AppendAllText(Path.Combine(evidence,"gates.jsonl"),JsonValue.Create(label).ToJsonString()+Environment.NewLine);}
        try
        {
            QueueFairness(owner,loader,Gate);
            ConcurrentWorkers(owner,Gate);
            foreach(var scenario in new[]{"before-prefill","mid-prefill","mid-decoder","before-publish","dispose-before-commit","exception-prefill","exception-decoder","exception-dispose","timeout"})FaultRecovery(owner,scenario,Gate);
            foreach(var mode in new[]{"slow","delta","events"})StreamFailure(owner,mode,Gate);
            LimitsAndReset(owner,Gate);
            Closing(owner,Gate);
        }
        finally{owner.Dispose();}
        Check.Equal(0L,loader.Budget.ReservedBytes,"runtime campaign final0");Check.Equal(0,loader.Budget.ActiveSessions,"runtime campaign final sessions0");
        File.WriteAllText(Path.Combine(evidence,"result.json"),new JsonObject{["status"]="PASS",["gates"]=gates,["finalControlledBytes"]=loader.Budget.ReservedBytes,["finalActiveSessions"]=loader.Budget.ActiveSessions,["highWaterBytes"]=loader.Budget.HighWaterBytes}.ToJsonString());
    }
    private static void QueueFairness(LoadedModel owner,ModelLoader loader,Action<string> gate)
    {
        using var entered=new ManualResetEventSlim();using var held=new ManualResetEventSlim();
        var trace=new RuntimeTrace{Callback=(p,i,n)=>{if(p==PlamoCheckpoint.BeforePrefill&&n==0){entered.Set();Wait(held,"queue hold");}}};
        var runtime=owner.CreateInferenceRuntime(new(){WorkerCount=1,MaxQueuedTasks=1,MaxSessions=3,MaxTerminalRecords=16});
        var a=new PlamoTranslationInferenceSession(runtime,owner,new(owner,new(){MaxNewTokens=4},trace),null);
        var b=new PlamoTranslationInferenceSession(runtime,owner,new(owner,new(){MaxNewTokens=4},trace),null);
        var c=runtime.CreatePlamoTranslationSession(owner,new(){MaxNewTokens=1});
        try
        {
            var first=a.Submit(new("Hello, world!"));Wait(entered,"active first");var busy=a.Snapshot;
            Check.ThrowsEngine(EngineError.SessionBusy,()=>a.Submit(new("Hi")),"busy rejection before reset");Check.Equal(busy,a.Snapshot,"busy snapshot unchanged");
            long reserved=loader.Budget.ReservedBytes,allocated=GC.GetTotalAllocatedBytes(true);
            var queued=b.Submit(new("Hello, world!"));long queueAlloc=GC.GetTotalAllocatedBytes(true)-allocated;
            Check.Equal(InferenceTaskStatus.Queued,queued.Snapshot.Status,"pending queued");Check.True(queueAlloc<1024*1024,"pending physical allocations below1MiB vs51MiB workspace");
            Check.True(loader.Budget.ReservedBytes-reserved>=PlamoBuffers.Bytes+32L*1024*1024,"queued task admits workspace and operation claims");
            var before=c.Snapshot;
            Check.ThrowsEngine(EngineError.BudgetExceeded,()=>c.Submit(new("Hi"),new(){ExpectedRevision=before.Revision}),"queue full refuses after wrapper reset");
            Check.Equal(before.Revision+1,c.Snapshot.Revision,"admission failure preserves reset revision");Check.True(before.SequenceId!=c.Snapshot.SequenceId&&!c.Snapshot.Busy&&c.Snapshot.CachedTokenCount==0,"admission failure reset but no writer/cache");
            Check.True(queued.Cancel(),"queued cancellation wins");Check.Equal(InferenceTaskStatus.Cancelled,queued.Completion.GetAwaiter().GetResult().Status,"cancelqueued completion");Check.Equal(0,b.Snapshot.CachedTokenCount,"cancelqueued rollback");
            held.Set();Check.Equal(InferenceTaskStatus.Completed,first.Completion.GetAwaiter().GetResult().Status,"first recovers");
            Check.True(!first.Cancel(),"cancel after commit loses");
            var idle=a.Snapshot;Check.ThrowsEngine(EngineError.StaleSessionRevision,()=>a.Submit(new("Hi"),new(){ExpectedRevision=idle.Revision-1}),"stale before reset");Check.Equal(idle,a.Snapshot,"stale cannot reset");
            var retry=c.Submit(new("Hi"),new(){ExpectedRevision=c.Snapshot.Revision});Check.Equal(InferenceTaskStatus.Completed,retry.Completion.GetAwaiter().GetResult().Status,"post-reset revision retry accepted");
            gate("queued claims/lazy physical workspace (allocation delta="+queueAlloc+")/queued cancel/busy/stale/pre-reset expected/post-reset admission refusal/retry/commit winner");
        }
        finally{held.Set();runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        // Fresh sessions, barrier ensures both inputs exist before the first decoder yield.
        using var fairnessEntered=new ManualResetEventSlim();using var fairnessHeld=new ManualResetEventSlim();
        var ordered=new ConcurrentQueue<InferenceTaskId>();int prefills=0;
        var fairTrace=new RuntimeTrace{Callback=(p,i,n)=>{if(p==PlamoCheckpoint.BeforePrefill&&Interlocked.Increment(ref prefills)==1){fairnessEntered.Set();Wait(fairnessHeld,"fairness barrier");}},OnStep=id=>ordered.Enqueue(id)};
        var fair=owner.CreateInferenceRuntime(new(){WorkerCount=1,MaxQueuedTasks=1,MaxSessions=2});
        try
        {
            var sa=new PlamoTranslationInferenceSession(fair,owner,new(owner,new(){MaxNewTokens=4},fairTrace),null);
            var sb=new PlamoTranslationInferenceSession(fair,owner,new(owner,new(){MaxNewTokens=4},fairTrace),null);
            var ta=sa.Submit(new("Hello, world!"));Wait(fairnessEntered,"fair first");var tb=sb.Submit(new("Hello, world!"));fairnessHeld.Set();
            var ra=ta.Completion.GetAwaiter().GetResult();var rb=tb.Completion.GetAwaiter().GetResult();Check.Equal(InferenceTaskStatus.Completed,ra.Status,"fairA");Check.Equal(InferenceTaskStatus.Completed,rb.Status,"fairB");
            Check.Sequence(Enumerable.Range(0,8).Select(i=>i%2==0?ta.TaskId:tb.TaskId),ordered,"one worker round-robin complete decoder inputs");
            Check.Sequence(ra.Output!.TokenIds,rb.Output!.TokenIds,"same source no cross-session contamination");
            gate("one-worker fairness between every complete decoder input, both full real results");
        }
        finally{fairnessHeld.Set();fair.DisposeAsync().AsTask().GetAwaiter().GetResult();}
    }
    private static void ConcurrentWorkers(LoadedModel owner,Action<string> gate)
    {
        using var entered=new CountdownEvent(2);using var held=new ManualResetEventSlim();
        var trace=new RuntimeTrace{Callback=(p,i,n)=>{if(p==PlamoCheckpoint.BeforePrefill){entered.Signal();Wait(held,"two-worker gate");}}};
        var runtime=owner.CreateInferenceRuntime(new(){WorkerCount=2,MaxQueuedTasks=0,MaxSessions=2});
        try
        {
            var a=new PlamoTranslationInferenceSession(runtime,owner,new(owner,new(){MaxNewTokens=1},trace),null);
            var b=new PlamoTranslationInferenceSession(runtime,owner,new(owner,new(){MaxNewTokens=1},trace),null);
            var ta=a.Submit(new("Hello, world!"));var tb=b.Submit(new("The server uses TCP port 8080."));
            Check.True(entered.Wait(TimeSpan.FromSeconds(60)),"both workers simultaneously own CPU/independent workspace");held.Set();
            var ra=ta.Completion.GetAwaiter().GetResult();var rb=tb.Completion.GetAwaiter().GetResult();Check.Equal(InferenceTaskStatus.Completed,ra.Status,"concurrentA");Check.Equal(InferenceTaskStatus.Completed,rb.Status,"concurrentB");
            Check.True(ta.TaskId!=tb.TaskId&&ta.Snapshot.SessionId!=tb.Snapshot.SessionId&&ta.Snapshot.SequenceId!=tb.Snapshot.SequenceId,"independent Core identities");
            Check.Equal(ra.Output!.InputTokenCount,ra.Output.CacheCount,"concurrentA cache");Check.Equal(rb.Output!.InputTokenCount,rb.Output.CacheCount,"concurrentB cache");
            gate("two simultaneous workers/CPU admissions/independent task session sequence workspace and caches");
        }
        finally{held.Set();runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();}
    }
    private static void FaultRecovery(LoadedModel owner,string scenario,Action<string> gate)
    {
        using var entered=new ManualResetEventSlim();using var held=new ManualResetEventSlim();
        int fired=0;bool enabled=true;
        bool Match(PlamoCheckpoint p,int i,int completed)=>scenario switch
        {
            "before-prefill" or "timeout"=>p==PlamoCheckpoint.BeforePrefill,
            "mid-prefill" or "exception-prefill"=>p==PlamoCheckpoint.Layer&&i==7&&completed==0,
            "mid-decoder" or "exception-decoder"=>p==PlamoCheckpoint.Layer&&i==0&&completed>0,
            "before-publish"=>p==PlamoCheckpoint.BeforePublish,
            _=>p==PlamoCheckpoint.Disposed
        };
        var trace=new RuntimeTrace{Callback=(p,i,n)=>
        {
            if(!enabled||!Match(p,i,n)||Interlocked.Exchange(ref fired,1)!=0)return;
            if(scenario.StartsWith("exception",StringComparison.Ordinal))throw new InvalidOperationException("injected "+scenario);
            entered.Set();Wait(held,"fault control "+scenario);
        }};
        var runtime=owner.CreateInferenceRuntime(new(){MaxSessions=1,MaxQueuedTasks=0,MaxTerminalRecords=4});
        try
        {
            var session=new PlamoTranslationInferenceSession(runtime,owner,new(owner,new(){MaxNewTokens=4},trace),null);
            var task=session.Submit(new("Hello, world!"),new(){Timeout=scenario=="timeout"?TimeSpan.FromSeconds(3):Timeout.InfiniteTimeSpan});
            if(!scenario.StartsWith("exception",StringComparison.Ordinal))
            {
                Wait(entered,"fault entered "+scenario);
                if(scenario=="timeout")Check.True(SpinWait.SpinUntil(()=>task.Snapshot.CancellationRequested,TimeSpan.FromSeconds(10)),"timer cancels active task");
                else Check.True(task.Cancel(),"cancellation before commit wins "+scenario);
                held.Set();
            }
            var result=task.Completion.GetAwaiter().GetResult();
            Check.Equal(scenario=="timeout"?InferenceTaskStatus.TimedOut:scenario.StartsWith("exception",StringComparison.Ordinal)?InferenceTaskStatus.Failed:InferenceTaskStatus.Cancelled,result.Status,"fault status "+scenario);
            Check.True(result.Output is null&&session.Snapshot.CachedTokenCount==0&&!session.Snapshot.Busy&&runtime.ActiveTaskCount==0,"fault rollback/writer/output "+scenario);
            Check.Equal(task.Snapshot.Revision,session.Snapshot.Revision,"failure no commit revision "+scenario);
            enabled=false;
            var retry=session.Submit(new("Hello, world!"));var recovered=retry.Completion.GetAwaiter().GetResult();Check.Equal(InferenceTaskStatus.Completed,recovered.Status,"same-session recovery "+scenario);
            Check.Sequence(new[]{53901,51145,50017,1},recovered.Output!.GeneratedTokenIds,"recovery complete max4 prefix "+scenario);
            Check.True(!retry.Cancel(),"success decision wins late cancellation "+scenario);
            gate(scenario+" cancel/failure null output/full rollback/released writer/retry; success-late-cancel loses");
        }
        finally{held.Set();runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();}
    }
    private static void StreamFailure(LoadedModel owner,string mode,Action<string> gate)
    {
        var runtime=owner.CreateInferenceRuntime(new(){MaxSessions=1,MaxQueuedTasks=0,StreamBufferCapacity=mode=="slow"?1:64,MaxDeltaChars=mode=="delta"?1:4096,MaxEventsPerTask=mode=="events"?1:100});
        try
        {
            var session=runtime.CreatePlamoTranslationSession(owner,new(){MaxNewTokens=4});var task=session.Submit(new("Hello, world!"),new(){Streaming=true});
            var result=task.Completion.GetAwaiter().GetResult();Check.Equal(InferenceTaskStatus.Failed,result.Status,"stream failure "+mode);
            Check.Equal(mode=="slow"?InferenceFailureReason.SlowConsumer:mode=="delta"?InferenceFailureReason.DeltaTooLarge:InferenceFailureReason.ResourceLimit,result.Error!.Reason,"stream reason");
            var events=ReadEvents(task).GetAwaiter().GetResult();Check.Equal(1,events.Count(x=>x.IsTerminal),"failure terminal exactlyone");Check.True(events[^1].IsTerminal&&events[^1].Delta is null,"terminal last/null");
            Check.True(result.Output is null&&session.Snapshot.CachedTokenCount==0&&!session.Snapshot.Busy,"backpressure full rollback");
            Check.Equal(InferenceTaskStatus.Completed,session.Submit(new("Hello, world!")).Completion.GetAwaiter().GetResult().Status,"same session nonstream retry");
            gate("stream "+mode+" failure/terminal/rollback/retry");
        }
        finally{runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();}
    }
    private static void LimitsAndReset(LoadedModel owner,Action<string> gate)
    {
        using var session=owner.CreatePlamoTranslationSession(new(){MaxNewTokens=1});
        string exact="a"+new string('\uee00',21845);Check.Equal(65536,Encoding.UTF8.GetByteCount(exact),"exact raw bytes");
        var maximum=session.Run(new(exact));var shortResult=session.Run(new("a"));Check.Sequence(shortResult.TokenIds,maximum.TokenIds,"raw65536 actual forward equals frozen boundary-drop short");
        foreach(var request in new[]{new PlamoTranslationRequest(exact+"x"),new PlamoTranslationRequest("\ud800"),new PlamoTranslationRequest(" "),new PlamoTranslationRequest("x<|plamo:bad"),new PlamoTranslationRequest("Hi","EN"),new PlamoTranslationRequest("Hi","en","zz")})
        {
            var before=session.Snapshot;Check.Throws<Exception>(()=>session.Run(request),"invalid raw/Unicode/language/reserved/blank");Check.True(!session.Snapshot.Busy&&session.Snapshot.CachedTokenCount==0&&before.SequenceId!=session.Snapshot.SequenceId,"independent invalid rollback");
        }
        using var canceled=new CancellationTokenSource();canceled.Cancel();var old=session.Snapshot;
        Check.Throws<OperationCanceledException>(()=>session.Run(new("Hi"),canceled.Token),"synchronous pre-cancel before reset");Check.Equal(old,session.Snapshot,"pre-cancel no reset");
        Check.Equal("",session.Run(new("Hello, world!")).Text,"retry after invalids");
        gate("actual rawUTF8 65536 forward/65537 refusal/strictUTF16/blank/reserved/languages/pre-cancel/reset/retry; normalized262144 unreachable after raw bound");
    }
    private static void Closing(LoadedModel owner,Action<string> gate)
    {
        foreach(bool closeRuntime in new[]{false,true})
        {
            using var entered=new ManualResetEventSlim();using var held=new ManualResetEventSlim();
            var trace=new RuntimeTrace{Callback=(p,i,n)=>{if(p==PlamoCheckpoint.BeforePrefill){entered.Set();Wait(held,"closing active");}}};
            var runtime=owner.CreateInferenceRuntime(new(){MaxSessions=2,MaxQueuedTasks=1});
            try
            {
                var a=new PlamoTranslationInferenceSession(runtime,owner,new(owner,new(){MaxNewTokens=1},trace),null);var b=runtime.CreatePlamoTranslationSession(owner,new(){MaxNewTokens=1});
                var active=a.Submit(new("Hello, world!"));Wait(entered,"close entered");var queued=b.Submit(new("Hi"));
                var drain=closeRuntime?runtime.DisposeAsync().AsTask():a.DisposeAsync().AsTask();
                Check.True(SpinWait.SpinUntil(()=>active.Snapshot.CancellationRequested,TimeSpan.FromSeconds(10)),"closing signals active cancellation");held.Set();drain.GetAwaiter().GetResult();
                Check.Equal(InferenceTaskStatus.Cancelled,active.Completion.GetAwaiter().GetResult().Status,"closing active rollback");
                Check.Equal(closeRuntime?InferenceTaskStatus.Cancelled:InferenceTaskStatus.Completed,queued.Completion.GetAwaiter().GetResult().Status,"queued shutdown outcome");
                gate((closeRuntime?"runtime":"session")+" close active/queued outcomes/drain");
            }
            finally{held.Set();runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();Check.Equal(0,runtime.SessionCount,"closed runtime session0");Check.Equal(0,runtime.ActiveTaskCount,"closed tasks0");}
        }
    }
    private static void Wait(ManualResetEventSlim signal,string label)=>Check.True(signal.Wait(TimeSpan.FromSeconds(60)),label);
    private sealed class RuntimeTrace:IPlamoTrace
    {
        internal Action<PlamoCheckpoint,int,int>? Callback;internal Action<InferenceTaskId>? OnStep;private int _completed;
        public void Checkpoint(PlamoCheckpoint p,int i)=>Callback?.Invoke(p,i,_completed);
        public void Step(InferenceTaskId id,string stage,int count){Interlocked.Increment(ref _completed);OnStep?.Invoke(id);}
    }
}
