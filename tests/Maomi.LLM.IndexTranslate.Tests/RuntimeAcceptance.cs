using System.Collections.Concurrent;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

static partial class Suite
{
    internal static void RuntimeAcceptance(string export,string output)
    {
        Directory.CreateDirectory(output);Provenance(output);
        var loader=new ModelLoader(new(){MaxControlledBytes=8L*1024*1024*1024,MaxCpuConcurrency=2},adapters:new ModelAdapterRegistry(IndexTranslateRuntime.Adapter));
        using var model=loader.Load(Path.Combine(export,"model.safetensors"));
        var records=new List<object>();
        TwoWorkers(model,records);Fairness(model,records);CommitWinners(model,records);StreamLimits(model,records);ClosingQueue(model,records);
        model.Dispose();Check.Equal(0L,loader.Budget.ReservedBytes,"runtime acceptance final controlled zero");Check.Equal(0,loader.Budget.ActiveSessions,"runtime acceptance final model leases zero");
        File.WriteAllText(Path.Combine(output,"runtime-results.json"),JsonSerializer.Serialize(records,new JsonSerializerOptions{WriteIndented=true}));
        File.WriteAllText(Path.Combine(output,"summary.json"),JsonSerializer.Serialize(new{passed=true,twoActualCpuWorkers=true,oneWorkerFairAfterNonpreemptivePrefill=true,cancelBeforeCommitAndLateWinner=true,slowStreamAndDeltaQuota=true,activeAndQueuedCloseDrained=true,finalControlledBytes=loader.Budget.ReservedBytes,finalLeases=loader.Budget.ActiveSessions,highWaterBytes=loader.Budget.HighWaterBytes}));
        Console.WriteLine("PASS actual two CPU workers, one-worker fairness, precommit dispose cancellation / late winner, stream quotas, active+queued shutdown and final zero");
    }
    private static IndexTranslateTranslationInferenceSession Traced(InferenceRuntime runtime,LoadedModel model,int max,IIndexTranslateTrace trace)=>new(runtime,model,new(model,new(){MaxNewTokens=max, ReuseLinearState=true, RetainedKvBlocks=3},trace),null);
    private static void FinishRuntime(InferenceRuntime runtime)
    {runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();Check.Equal(0,runtime.ActiveTaskCount,"runtime tasks final zero");Check.Equal(0,runtime.SessionCount,"runtime sessions final zero");Check.Equal(0L,runtime.RetainedInputBytes,"runtime retained bytes final zero");Check.Equal(0,runtime.TerminalRecordCount,"runtime metadata final zero");}
    private static void TwoWorkers(LoadedModel model,List<object> records)
    {
        var runtime=model.CreateInferenceRuntime(new(){WorkerCount=2,MaxSessions=2,MaxTerminalRecords=0});using var entered=new CountdownEvent(2);using var release=new ManualResetEventSlim();
        int inside=0,maximum=0;
        IndexCallbackTrace Make()=>new((point,_)=>{if(point!=IndexTranslateCheckpoint.BeforePrefill)return;int concurrent=Interlocked.Increment(ref inside);int old;do{old=maximum;if(old>=concurrent)break;}while(Interlocked.CompareExchange(ref maximum,concurrent,old)!=old);entered.Signal();Check.True(release.Wait(TimeSpan.FromSeconds(30)),"two CPU release");Interlocked.Decrement(ref inside);});
        var ta=Make();var tb=Make();var a=Traced(runtime,model,1,ta);var b=Traced(runtime,model,1,tb);
        try
        {
            var first=a.Submit(new("Hello, world!"));var second=b.Submit(new("The server uses TCP port 8080."));
            Check.True(entered.Wait(TimeSpan.FromSeconds(30)),"two workers simultaneously INSIDE CPU admitted actual neural operations");Check.Equal(2,maximum,"actual simultaneous CPU admitted workers");
            Check.True(first.TaskId!=second.TaskId && a.Snapshot.SessionId!=b.Snapshot.SessionId && a.Snapshot.SequenceId!=b.Snapshot.SequenceId,"two sessions task/sequence ownership distinct");release.Set();
            var ra=IndexCompleted(first);var rb=IndexCompleted(second);Check.Equal(1,ta.Clears,"worker A zero state");Check.Equal(1,tb.Clears,"worker B zero state");records.Add(new{caseName="two-workers",maximum,first=first.Snapshot,second=second.Snapshot,ra,rb});
        }
        finally{release.Set();FinishRuntime(runtime);}
    }
    private sealed class FairTrace(string label,ConcurrentQueue<string> order,Action<IndexTranslateCheckpoint,int>? callback=null):IIndexTranslateTrace
    {
        internal int Clears;
        public void Step(InferenceTaskId id,string stage,int count)=>order.Enqueue(label+"."+stage+"."+count);
        public void Checkpoint(IndexTranslateCheckpoint point,int index)=>callback?.Invoke(point,index);
        public void LinearStateCleared(ReadOnlySpan<float> recurrent,ReadOnlySpan<float> conv){foreach(float v in recurrent)Check.Equal(0f,v,"fair complete recurrent zero");foreach(float v in conv)Check.Equal(0f,v,"fair complete conv zero");Clears++;}
    }
    private static void Fairness(LoadedModel model,List<object> records)
    {
        var runtime=model.CreateInferenceRuntime(new(){WorkerCount=1,MaxSessions=2,MaxTerminalRecords=0});using var entered=new ManualResetEventSlim();using var release=new ManualResetEventSlim();var order=new ConcurrentQueue<string>();
        var ta=new FairTrace("A",order,(p,_)=>{if(p==IndexTranslateCheckpoint.BeforePrefill){entered.Set();Check.True(release.Wait(TimeSpan.FromSeconds(30)),"fairness release");}});var tb=new FairTrace("B",order);
        var a=Traced(runtime,model,3,ta);var b=Traced(runtime,model,2,tb);
        try
        {
            var first=a.Submit(new("Hello, world!"));Check.True(entered.Wait(TimeSpan.FromSeconds(30)),"fairness A admitted");var second=b.Submit(new("Hello, world!"));
            Check.Equal(0,tb.Clears,"queued B has no allocated operation state disposal");release.Set();var ra=IndexCompleted(first);var rb=IndexCompleted(second);var sequence=order.ToArray();
            Check.Equal(5,sequence.Length,"five complete forward fragments");Check.Sequence(new[]{"A","B","A","B","A"},sequence.Select(s=>s[..1]),"single worker exact FIFO token yield fairness");
            Check.True(sequence[0].Contains("Prefill") && sequence[1].Contains("Prefill"),"prefill one documented nonpreemptive fragment");Check.Equal(1,ta.Clears,"fair A zero state");Check.Equal(1,tb.Clears,"fair B zero state");records.Add(new{caseName="one-worker-fairness",sequence,ra,rb});
        }
        finally{release.Set();FinishRuntime(runtime);}
    }
    private static void CommitWinners(LoadedModel model,List<object> records)
    {
        foreach(bool cancelBeforeCommit in new[]{true,false})
        {
            var runtime=model.CreateInferenceRuntime(new(){MaxSessions=1,MaxTerminalRecords=0});using var entered=new ManualResetEventSlim();using var release=new ManualResetEventSlim();
            var trace=new IndexCallbackTrace((point,_)=>{if(point==IndexTranslateCheckpoint.Disposed && cancelBeforeCommit){entered.Set();Check.True(release.Wait(TimeSpan.FromSeconds(30)),"precommit operation disposed release");}});var session=Traced(runtime,model,1,trace);
            try
            {
                var task=session.Submit(new("Hello, world!"));bool won;
                if(cancelBeforeCommit){Check.True(entered.Wait(TimeSpan.FromSeconds(30)),"real operation disposal before Core single commit decision");Check.Equal(1,trace.Clears,"before decision linear already cleared");won=task.Cancel();Check.True(won,"precommit cancellation wins");release.Set();}
                else won=false;
                var result=task.Completion.GetAwaiter().GetResult();
                if(cancelBeforeCommit){Check.Equal(InferenceTaskStatus.Cancelled,result.Status,"precommit cancellation result");Check.Equal(0,session.Snapshot.CachedTokenCount,"precommit cancellation rollback");Check.True(result.Output is null,"precommit result withheld");}
                else{Check.Equal(InferenceTaskStatus.Completed,result.Status,"success decision winner");won=task.Cancel();Check.True(!won,"late after commit cancellation loses");Check.Equal(35,session.Snapshot.CachedTokenCount,"late cancellation preserves actual committed KV");Check.Equal(InferenceTaskStatus.Completed,task.Snapshot.Status,"late cancellation cannot alter status");}
                records.Add(new{caseName=cancelBeforeCommit?"cancel-before-core-commit":"cancel-after-core-commit",cancelReturned=won,result,snapshot=task.Snapshot,session=session.Snapshot,clears=trace.Clears});
            }
            finally{release.Set();FinishRuntime(runtime);}
        }
    }
    private static void StreamLimits(LoadedModel model,List<object> records)
    {
        foreach(string kind in new[]{"slow","delta","events","chars","slow-cancel-race"})
        {
            var options=new InferenceRuntimeOptions{MaxSessions=1,MaxTerminalRecords=0,StreamBufferCapacity=kind.StartsWith("slow")?0:16,MaxDeltaChars=kind=="delta"?0:4096,MaxEventsPerTask=kind=="events"?0:65536,MaxStreamCharsPerTask=kind=="chars"?0:1024};
            var runtime=model.CreateInferenceRuntime(options);using var entered=new ManualResetEventSlim();using var release=new ManualResetEventSlim();
            var trace=new IndexCallbackTrace((point,_)=>{if(kind=="slow-cancel-race" && point==IndexTranslateCheckpoint.Disposed){entered.Set();Check.True(release.Wait(TimeSpan.FromSeconds(30)),"slow/cancel race release");}});var session=Traced(runtime,model,1,trace);
            try
            {
                var task=session.Submit(new("Hello, world!"),new(){Streaming=true,RequestId=kind});
                if(kind=="slow-cancel-race"){Check.True(entered.Wait(TimeSpan.FromSeconds(30)),"actual slow stream failure reached dispose");task.Cancel();release.Set();}
                var result=task.Completion.GetAwaiter().GetResult();Check.Equal(InferenceTaskStatus.Failed,result.Status,"actual stream limit "+kind);
                var expected=kind.StartsWith("slow")?InferenceFailureReason.SlowConsumer:kind=="delta"?InferenceFailureReason.DeltaTooLarge:InferenceFailureReason.ResourceLimit;
                Check.Equal(expected,result.Error!.Reason,"first stream failure wins "+kind);Check.True(result.Output is null,"stream failure withholds output");Check.Equal(0,session.Snapshot.CachedTokenCount,"stream failure Core rollback");Check.Equal(1,trace.Clears,"stream failure all18 states zero");
                var events=new List<InferenceEvent>();Task.Run(async()=>{await foreach(var ev in task.Events)events.Add(ev);}).GetAwaiter().GetResult();Check.Equal(1,events.Count,"stream failure terminal only");Check.True(events[0].IsTerminal && events[0].Delta is null && events[0].Status==result.Status,"stream failure terminal identity/status/null");
                records.Add(new{caseName=kind,result,events,snapshot=task.Snapshot,session=session.Snapshot});
            }
            finally{release.Set();FinishRuntime(runtime);}
        }
    }
    private static void ClosingQueue(LoadedModel model,List<object> records)
    {
        foreach(bool closeRuntime in new[]{true,false})
        {
            var runtime=model.CreateInferenceRuntime(new(){WorkerCount=1,MaxSessions=2,MaxTerminalRecords=0});using var entered=new ManualResetEventSlim();using var release=new ManualResetEventSlim();
            var ta=new IndexCallbackTrace((p,i)=>{if(p==IndexTranslateCheckpoint.Layer && i==0){entered.Set();Check.True(release.Wait(TimeSpan.FromSeconds(30)),"close active+queued release");}});var tb=new IndexCallbackTrace((_,_)=>{});var a=Traced(runtime,model,1,ta);var b=Traced(runtime,model,1,tb);
            try
            {
                var first=a.Submit(new("Hello"));Check.True(entered.Wait(TimeSpan.FromSeconds(30)),"close actual active layer");var second=b.Submit(new("Hi"));
                Task closing=closeRuntime?runtime.DisposeAsync().AsTask():Task.WhenAll(a.DisposeAsync().AsTask(),b.DisposeAsync().AsTask());release.Set();closing.GetAwaiter().GetResult();
                Check.Equal(InferenceTaskStatus.Cancelled,first.Completion.GetAwaiter().GetResult().Status,"close active drained");Check.Equal(InferenceTaskStatus.Cancelled,second.Completion.GetAwaiter().GetResult().Status,"close queued drained");Check.Equal(1,ta.Clears,"close active full states zero");Check.Equal(0,tb.Clears,"queued NN state never allocated");
                records.Add(new{caseName=closeRuntime?"runtime-close-active-queued":"sessions-close-active-queued",first=first.Snapshot,second=second.Snapshot,activeStateClears=ta.Clears,queuedStateClears=tb.Clears});
            }
            finally{release.Set();FinishRuntime(runtime);}
        }
    }
}
