using System.Collections;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.State;

static partial class Suite
{
    internal static void NetworkFinal(string export,string output)
    {
        Directory.CreateDirectory(output);Provenance(output);var loader=Loader(12L*1024*1024*1024);
        using var model=loader.Load(Path.Combine(export,"model.safetensors"));
        Check.Equal(40678524,IndexTranslateBuffers.Bytes,"overlaid mixer and projection scratch extent");
        Check.Equal(513,IndexTranslateBuffers.Rows,"full-prefix diagnostic logical row ceiling");
        ModelIdentity(model,loader,export);
        ActiveClose(model);
        IndexTranslateTranslationResult result;
        using(var session=model.CreateIndexTranslateTranslationSession(new(){MaxNewTokens=1}))
        {
            result=session.Run(new("Hello, world!"));Check.Sequence(new[]{248044},result.GeneratedTokenIds,"final binary actual forced EOS");
            Check.Equal(35,result.CacheCount,"final binary actual all-layer forward");
            File.WriteAllText(Path.Combine(output,"result.json"),JsonSerializer.Serialize(result));
        }
        model.Dispose();Check.Equal(0L,loader.Budget.ReservedBytes,"final focused run controlled zero");
        Check.Equal(248044,result.GeneratedTokenIds[0],"final immutable output survives model/runtime teardown");
        File.WriteAllText(Path.Combine(output,"summary.json"),JsonSerializer.Serialize(new{passed=true,finalControlledBytes=loader.Budget.ReservedBytes,scope="Final source/PDB/binary, exact scratch extent, second-model identity mismatch and real forced-EOS forward. Broad math and lifecycle evidence are bound separately to their original source/binary phases."}));
        Console.WriteLine("PASS final binary second-model identity guard, actual NN forward/forced EOS, output ownership and zero controlled bytes");
    }
    private static void ActiveClose(LoadedModel model)
    {
        foreach(bool closeRuntime in new[]{false,true})
        {
            using var entered=new ManualResetEventSlim();using var release=new ManualResetEventSlim();
            var runtime=model.CreateInferenceRuntime(new(){MaxSessions=1});
            var trace=new IndexCallbackTrace((point,index)=>
            {
                if(point==IndexTranslateCheckpoint.Layer && index==0){entered.Set();Check.True(release.Wait(TimeSpan.FromSeconds(20)),"active close release");}
            });
            var session=new IndexTranslateTranslationInferenceSession(runtime,model,new(model,new(){MaxNewTokens=1},trace),null);
            try
            {
                var task=session.Submit(new("Hello"));Check.True(entered.Wait(TimeSpan.FromSeconds(20)),"active close after actual first linear layer");
                var close=closeRuntime?runtime.DisposeAsync():session.DisposeAsync();release.Set();
                Check.Equal(InferenceTaskStatus.Cancelled,task.Completion.GetAwaiter().GetResult().Status,"active runtime/session close cancels transaction");
                close.AsTask().GetAwaiter().GetResult();Check.Equal(1,trace.Clears,"active close clears actual nonzero linear state");
                Check.Equal(0,session.Snapshot.CachedTokenCount,"active close drops Core KV");
            }
            finally{release.Set();runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        }
        Console.WriteLine("PASS active session/runtime close after first real neural layer, linear zeroing and Core KV rollback");
    }
    internal static void NetworkContracts(string export,string source,string output)
    {
        Directory.CreateDirectory(output); Provenance(output);
        var loader=Loader(12L*1024*1024*1024);using var model=loader.Load(Path.Combine(export,"model.safetensors"));
        using var records=new StreamWriter(Path.Combine(output,"results.jsonl")){AutoFlush=true};
        Sampler(); InitialSequences(model,source,records);
        Check.Throws<ArgumentOutOfRangeException>(()=>new IndexTranslateTranslationProgram(model,new(){MaxNewTokens=0}),"zero maxnew");
        Check.Throws<ArgumentOutOfRangeException>(()=>new IndexTranslateTranslationProgram(model,new(){MaxNewTokens=161}),"above160 maxnew");
        ManualAndEvents(model,records); ModelIdentity(model,loader,export); IndependentAndFailures(model,records); LazyState(model); SyncGuards(model);
        IndexTranslateTranslationResult final;
        using(var runtime=new IndexRuntimeOwner(model.CreateInferenceRuntime(new(){MaxSessions=2})))
        {
            var session=runtime.Value.CreateIndexTranslateTranslationSession(model,new(){MaxNewTokens=1});
            try
            {
                model.Dispose(); long before=loader.Budget.ReservedBytes;
                Check.ThrowsEngine(EngineError.ModelClosing,()=>IndexTranslateCodec.Prepare(model,"Hello"),"closed owner rejects new codec lease");
                Check.ThrowsEngine(EngineError.ModelClosing,()=>model.CreateIndexTranslateTranslationSession(),"closed owner sync factory cleanup");
                Check.Equal(before,loader.Budget.ReservedBytes,"faulted sync factory runtime metadata cleanup");
                final=IndexCompleted(session.Submit(new("Hello, world!")));Record(records,"existing-lease-after-owner-close",final);
            }
            finally{session.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        }
        Check.Equal(0L,loader.Budget.ReservedBytes,"all resources final zero");Check.Equal(0,loader.Budget.ActiveSessions,"all model leases final zero");
        Check.Equal(248044,final.GeneratedTokenIds[0],"output survives runtime/model teardown");
        Check.True(final.TokenIds is not ICollection && final.GeneratedTokenIds is not ICollection,"no mutable-array SyncRoot escape");
        File.WriteAllText(Path.Combine(output,"contracts-summary.json"),JsonSerializer.Serialize(new{passed=true,finalControlledBytes=loader.Budget.ReservedBytes,activeModelLeases=loader.Budget.ActiveSessions,scope="Task3 focused neural sequences and Core contracts; full60/AOT/concurrency/capacity/performance remain Task4"}));
        Console.WriteLine("PASS Task3 initial complete sequences and actual Core contracts; final controlled bytes/leases zero");
    }
    private static void Record(StreamWriter records,string label,IndexTranslateTranslationResult result)=>records.WriteLine(JsonSerializer.Serialize(new{label,result}));
    private static void Sampler()
    {
        float[] values=new float[IndexTranslateProfile.VocabularySize];Array.Fill(values,-100f);values[7]=values[9]=3;
        Check.Equal(7,IndexTranslateTranslationProgram.Select(values,default),"lowest ID tie");values[248319]=4;
        Check.Equal(248319,IndexTranslateTranslationProgram.Select(values,default),"all padded vocabulary rows eligible");
        values[1000]=float.NaN;Check.Throws<ArithmeticException>(()=>IndexTranslateTranslationProgram.Select(values,default),"nonfinite nonwinning row");
        Console.WriteLine("PASS exact greedy tie/full padded vocab/nonfinite contracts");
    }
    private static void InitialSequences(LoadedModel model,string source,StreamWriter records)
    {
        Identity(Path.Combine(source,"reference-v1/index.json"),"bd533e434f8a66d9d3f0bc7c23ce2cce833ef59da970c75c0f8b5c1e9f7c7444");
        using var index=Read(Path.Combine(source,"reference-v1"),"index.json");
        using var session=model.CreateIndexTranslateTranslationSession();
        foreach(int number in new[]{1,57,58,59,60})
        {
            string name=$"prediction-{number:00}.json";VerifyFile(Path.Combine(source,"reference-v1",name),index.RootElement.GetProperty("files").GetProperty(name));
            using var doc=Read(Path.Combine(source,"reference-v1"),name);var row=doc.RootElement;
            var result=session.Run(new(Text(row,"source"),Text(row,"sourceLanguage"),Text(row,"targetLanguage")));
            Check.Sequence(Ids(row,"tokenIds"),result.TokenIds,"initial full sequence "+name);
            Check.Sequence(Ids(row,"generatedTokenIds"),result.GeneratedTokenIds,"initial generated sequence "+name);
            Check.Equal(Text(row,"output"),result.Text,"initial source text "+name);
            Check.Equal(row.GetProperty("sourceTokenCount").GetInt32(),result.SourceTokenCount,"source count "+name);
            Check.Equal(row.GetProperty("inputCount").GetInt32(),result.InputTokenCount,"input count "+name);
            Check.Equal(result.TokenIds.Count-1,result.CacheCount,"final EOS not forwarded "+name);
            Check.True(!result.ForcedEos,"natural EOS "+name);Record(records,name,result);
            Console.WriteLine("PASS complete initial "+name+" generated="+result.GeneratedTokenCount);
        }
    }
    private static void ManualAndEvents(LoadedModel model,StreamWriter records)
    {
        using var runtime=new IndexRuntimeOwner(model.CreateInferenceRuntime(new(){MaxSessions=3,StreamBufferCapacity=16}));
        var program=new IndexTranslateTranslationProgram(model,new(){MaxNewTokens=1});
        var noCache=runtime.Value.CreateSession(model,IndexTranslateRuntime.Adapter,program);
        try{Check.Equal(EngineError.UnsupportedProfile,noCache.Submit(new("Hello")).Completion.GetAwaiter().GetResult().Error!.Code!.Value,"manual missing KV fails closed");}
        finally{noCache.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        var manual=runtime.Value.CreateSession(model,IndexTranslateRuntime.Adapter,program,new(){KvCacheLayout=new(6,2,256,512,KvCacheElementType.Float32)});
        try
        {
            var first=IndexCompleted(manual.Submit(new("Hello, world!")));var before=manual.Snapshot;
            Check.Equal(35,before.CachedTokenCount,"manual actual KV");
            Check.Equal(InferenceTaskStatus.Failed,manual.Submit(new("other")).Completion.GetAwaiter().GetResult().Status,"manual nonempty cache refused");
            Check.Equal(before,manual.Snapshot,"manual rejection preserves cache and revision");
            manual.ResetSession();Check.Equal(0,manual.Snapshot.CachedTokenCount,"manual idle reset");Record(records,"manual-core",first);
        }
        finally{manual.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        var session=runtime.Value.CreateIndexTranslateTranslationSession(model,new(){MaxNewTokens=3});
        try
        {
            var task=session.Submit(new("Hello, world!"),new(){Streaming=true,RequestId="task3-events"});var events=new List<InferenceEvent>();
            var consume=Task.Run(async()=>{await foreach(var item in task.Events)events.Add(item);});
            var result=IndexCompleted(task);consume.WaitAsync(TimeSpan.FromMinutes(2)).GetAwaiter().GetResult();
            Check.Sequence(new[]{109266,3709,248044},result.GeneratedTokenIds,"actual decoder yields plus forced EOS");
            Check.Equal(4,events.Count,"three decimal deltas plus terminal");
            for(int i=0;i<3;i++)
            {
                Check.Equal(result.GeneratedTokenIds[i].ToString(CultureInfo.InvariantCulture),events[i].Delta!,"decimal token delta incl EOS");
                Check.Equal(task.TaskId,events[i].TaskId,"Core task ownership");Check.Equal(session.Snapshot.SessionId,events[i].SessionId,"Core session ownership");
                Check.Equal((long)i,events[i].EventIndex,"Core event ordering");Check.True(!events[i].IsTerminal,"data event");
            }
            Check.True(events[^1].IsTerminal && events[^1].Delta is null,"Core terminal null delta");Check.Equal(37,result.CacheCount,"cache=input+generated-1");
            records.WriteLine(JsonSerializer.Serialize(new{label="actual-core-events",events}));Record(records,"streamed-forced-three",result);
        }
        finally{session.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        using var exact=model.CreateIndexTranslateTranslationSession(new(){MaxNewTokens=5});
        var last=exact.Run(new("Hello, world!"));Check.Equal(248044,last.GeneratedTokenIds[^1],"final slot forced even if natural alternative EOS248046");
        Check.True(last.ForcedEos && last.ReachedTokenLimit,"applied last-slot processor flag");Record(records,"forced-final-natural-slot",last);
        Console.WriteLine("PASS manual preconditions, actual Core events/identity/decimal EOS and final-slot policy");
    }
    private static void ModelIdentity(LoadedModel first,ModelLoader loader,string export)
    {
        using var other=loader.Load(Path.Combine(export,"model.safetensors"));
        using var runtime=new IndexRuntimeOwner(first.CreateInferenceRuntime(new(){MaxSessions=1}));
        var trace=new IndexCallbackTrace((_,_)=>{});
        var session=runtime.Value.CreateSession(other,IndexTranslateRuntime.Adapter,new IndexTranslateTranslationProgram(first,new(){MaxNewTokens=1},trace),
            new(){KvCacheLayout=new(6,2,256,512,KvCacheElementType.Float32)});
        try
        {
            var result=session.Submit(new("Hello")).Completion.GetAwaiter().GetResult();
            Check.Equal(InferenceTaskStatus.Failed,result.Status,"program bound to a different loaded-model instance");
            Check.Equal(EngineError.UnsupportedProfile,result.Error!.Code!.Value,"manual model identity fails closed");
            Check.Equal(0,session.Snapshot.CachedTokenCount,"identity refusal has no cache writes");Check.Equal(0,trace.Clears,"identity refusal never allocates linear state");
        }
        finally{session.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        Console.WriteLine("PASS actual second-model identity mismatch before neural state allocation");
    }
    private static void IndependentAndFailures(LoadedModel model,StreamWriter records, bool reuse = false)
    {
        using var runtime=new IndexRuntimeOwner(model.CreateInferenceRuntime(new(){MaxSessions=2}));
        using var entered=new ManualResetEventSlim();using var release=new ManualResetEventSlim();
        bool block=true;var trace=new IndexCallbackTrace((point,_)=>{if(block&&point==IndexTranslateCheckpoint.BeforePrefill){entered.Set();Check.True(release.Wait(TimeSpan.FromSeconds(30)),"release initial gate");}});
        var session=new IndexTranslateTranslationInferenceSession(runtime.Value,model,new(model,new(){MaxNewTokens=1, ReuseLinearState=reuse, RetainedKvBlocks=reuse?3:0},trace),null);
        try
        {
            using var stop=new CancellationTokenSource();var before=session.Snapshot;
            var task=session.Submit(new("Hello, world!"),new(){ExpectedRevision=before.Revision},stop.Token);
            Check.True(entered.Wait(TimeSpan.FromSeconds(30)),"entered actual operation");var active=session.Snapshot;
            Check.True(active.Busy && active.SequenceId!=before.SequenceId,"independent reset then Core writer");
            Check.ThrowsEngine(EngineError.SessionBusy,()=>session.Submit(new("other"),new(){ExpectedRevision=-1}),"Busy before stale/reset");Check.Equal(active,session.Snapshot,"Busy no state cleared");
            stop.Cancel();block=false;release.Set();Check.Equal(InferenceTaskStatus.Cancelled,task.Completion.GetAwaiter().GetResult().Status,"prefill entry cancel");
            Check.Equal(0,session.Snapshot.CachedTokenCount,"prefill cancel empty rollback");var idle=session.Snapshot;
            Check.ThrowsEngine(EngineError.StaleSessionRevision,()=>session.Submit(new("Hello"),new(){ExpectedRevision=idle.Revision-1}),"stale before reset");Check.Equal(idle,session.Snapshot,"stale snapshot unchanged");
            Check.Throws<OperationCanceledException>(()=>session.Submit(new("Hello"),cancellationToken:stop.Token),"pre-cancel before reset");Check.Equal(idle,session.Snapshot,"pre-cancel snapshot unchanged");
            var retry=session.Submit(new("Hello, world!"),new(){ExpectedRevision=idle.Revision});var result=IndexCompleted(retry);Check.True(task.TaskId!=retry.TaskId,"retry new task identity");
            var sequence=session.Snapshot.SequenceId;var repeat=IndexCompleted(session.Submit(new("Hello, world!")));
            Check.True(sequence!=session.Snapshot.SequenceId,"same request independent sequence");Check.Sequence(result.TokenIds,repeat.TokenIds,"fresh same request recurrence");
            foreach(string text in new[]{"The server uses TCP port 8080.",string.Join(" ",Enumerable.Repeat("The server is ready.",12)),"Hi"})
            {var other=IndexCompleted(session.Submit(new(text)));Check.True(!result.TokenIds.SequenceEqual(other.TokenIds),"different/short-long input independent");Record(records,"independent-"+other.InputTokenCount,other);}
            var raw=IndexCompleted(session.Submit(new(new string(' ',65531)+"Hello")));
            Check.Equal(1,raw.SourceTokenCount,"maximum raw UTF8 preparation strips source before counted encoding");
            Record(records,"maximum-raw-whitespace",raw);
            Record(records,"retry",result);
        }
        finally{release.Set();session.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        foreach(var scenario in new[]{"prefill-partial-cancel","prefill-complete-cancel","decoder-partial-cancel","decoder-complete-cancel","publish-cancel","prefill-fault","publish-fault"})
        {
            using var stop=new CancellationTokenSource();bool inject=true;int forwards=0;
            var observed=new IndexCallbackTrace((point,index)=>
            {
                if(point==IndexTranslateCheckpoint.AfterForward)forwards=index;
                bool hit=scenario switch
                {
                    "prefill-partial-cancel" or "prefill-fault"=>point==IndexTranslateCheckpoint.Layer && index==0 && forwards==0,
                    "prefill-complete-cancel"=>point==IndexTranslateCheckpoint.AfterForward && index==1,
                    "decoder-partial-cancel"=>point==IndexTranslateCheckpoint.Layer && index==0 && forwards==1,
                    "decoder-complete-cancel"=>point==IndexTranslateCheckpoint.AfterForward && index==2,
                    _=>point==IndexTranslateCheckpoint.BeforePublish
                };
                if(!inject||!hit)return;inject=false;if(scenario.EndsWith("fault",StringComparison.Ordinal))throw new ArithmeticException("injected "+scenario);stop.Cancel();
            });
            var tested=new IndexTranslateTranslationInferenceSession(runtime.Value,model,new(model,new(){MaxNewTokens=2, ReuseLinearState=reuse, RetainedKvBlocks=reuse?3:0},observed),null);
            try
            {
                var failed=tested.Submit(new("Hello, world!"),cancellationToken:stop.Token).Completion.GetAwaiter().GetResult();
                Check.Equal(scenario.EndsWith("fault",StringComparison.Ordinal)?InferenceTaskStatus.Failed:InferenceTaskStatus.Cancelled,failed.Status,scenario);
                Check.True(failed.Output is null,"no partial result "+scenario);Check.Equal(0,tested.Snapshot.CachedTokenCount,"transaction rollback "+scenario);
                var retry=IndexCompleted(tested.Submit(new("Hello, world!")));Check.Sequence(new[]{109266,248044},retry.GeneratedTokenIds,"fresh recurrence retry "+scenario);
                Check.Equal(36,retry.CacheCount,"retry actual all-layer cache "+scenario);Check.Equal(2,observed.Clears,"linear arrays cleared on failed and success outcomes "+scenario);
                Record(records,scenario+"-retry",retry);Console.WriteLine("PASS "+scenario+" rollback and fresh retry");
            }
            finally{tested.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        }
        // Timeout is requested while the real worker owns its admitted operation.
        using var timeoutEntered=new ManualResetEventSlim();using var timeoutRelease=new ManualResetEventSlim();
        var timeoutTrace=new IndexCallbackTrace((point,_)=>{if(point==IndexTranslateCheckpoint.BeforePrefill){timeoutEntered.Set();Check.True(timeoutRelease.Wait(TimeSpan.FromSeconds(10)),"timeout release");}});
        var timed=new IndexTranslateTranslationInferenceSession(runtime.Value,model,new(model,new(){MaxNewTokens=1, ReuseLinearState=reuse, RetainedKvBlocks=reuse?3:0},timeoutTrace),null);
        try
        {
            var task=timed.Submit(new("Hello"),new(){Timeout=TimeSpan.FromMilliseconds(250)});Check.True(timeoutEntered.Wait(TimeSpan.FromSeconds(5)),"actual timeout stage entry");
            Check.True(SpinWait.SpinUntil(()=>task.Snapshot.CancellationRequested,TimeSpan.FromSeconds(5)),"timeout cancellation requested");timeoutRelease.Set();
            Check.Equal(InferenceTaskStatus.TimedOut,task.Completion.GetAwaiter().GetResult().Status,"actual timeout outcome");Check.Equal(0,timed.Snapshot.CachedTokenCount,"timeout empty rollback");Check.Equal(1,timeoutTrace.Clears,"timeout clears operation linear arrays");
        }
        finally{timeoutRelease.Set();timed.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        Console.WriteLine("PASS Busy/stale/pre-cancel, independent repeat/different/short-long, stage cancel/fault/timeout and full linear cleanup");
    }
    private static void LazyState(LoadedModel model)
    {
        using var held=new ManualResetEventSlim();using var release=new ManualResetEventSlim();
        var cpu=Task.Run(()=>model.CpuScheduler.Execute(_=>{held.Set();Check.True(release.Wait(TimeSpan.FromSeconds(20)),"CPU hold release");}));
        Check.True(held.Wait(TimeSpan.FromSeconds(5)),"shared CPU held");
        using var runtime=new IndexRuntimeOwner(model.CreateInferenceRuntime(new(){WorkerCount=1,MaxQueuedTasks=1,MaxSessions=2}));
        int entered=0;var trace=new IndexCallbackTrace((_,_)=>Interlocked.Increment(ref entered));var program=new IndexTranslateTranslationProgram(model,new(){MaxNewTokens=1},trace);
        var one=new IndexTranslateTranslationInferenceSession(runtime.Value,model,program,null);var two=new IndexTranslateTranslationInferenceSession(runtime.Value,model,program,null);
        try
        {
            long before=GC.GetTotalAllocatedBytes(true);
            var first=one.Submit(new("Hello"));var second=two.Submit(new("Hello"));
            long allocated=GC.GetTotalAllocatedBytes(true)-before;
            Check.True(allocated<IndexTranslateLinearState.RawBytes/2,"queued tasks do not allocate raw state or arena");Check.Equal(0,Volatile.Read(ref entered),"no operation executes before CPU admission");
            first.Cancel();second.Cancel();release.Set();cpu.GetAwaiter().GetResult();
            Check.Equal(InferenceTaskStatus.Cancelled,first.Completion.GetAwaiter().GetResult().Status,"CPU waiting cancelled");Check.Equal(InferenceTaskStatus.Cancelled,second.Completion.GetAwaiter().GetResult().Status,"queued cancelled");
            Console.WriteLine("PASS lazy CPU-admitted state/arena; total allocation during two submissions="+allocated);
        }
        finally{release.Set();cpu.GetAwaiter().GetResult();one.DisposeAsync().AsTask().GetAwaiter().GetResult();two.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        using var refusedRuntime=new IndexRuntimeOwner(model.CreateInferenceRuntime(new(){MaxOperationStateBytes=1}));
        var refused=refusedRuntime.Value.CreateIndexTranslateTranslationSession(model,new(){MaxNewTokens=1});
        try
        {
            var before=refused.Snapshot;Check.ThrowsEngine(EngineError.BudgetExceeded,()=>refused.Submit(new("Hello")),"state allowance refused before operation");
            Check.True(refused.Snapshot.Revision>before.Revision && refused.Snapshot.SequenceId!=before.SequenceId,"post-reset admission failure revision visible for retry");
        }
        finally{refused.DisposeAsync().AsTask().GetAwaiter().GetResult();}
    }
    private static void SyncGuards(LoadedModel model)
    {
        for(int scheduling=0;scheduling<3;scheduling++)
        {
            Action exercise=()=>
            {
                var previous=SynchronizationContext.Current;var context=new IndexRejectPostContext();SynchronizationContext.SetSynchronizationContext(context);
                try{using var session=model.CreateIndexTranslateTranslationSession(new(){MaxNewTokens=1});Check.Equal(1,session.Run(new("Hello")).GeneratedTokenCount,"sync run");session.Dispose();Check.True(ReferenceEquals(context,SynchronizationContext.Current),"caller SyncContext restored");}
                finally{SynchronizationContext.SetSynchronizationContext(previous);}
            };
            if(scheduling==0)exercise();else if(scheduling==1)Task.Run(exercise).WaitAsync(TimeSpan.FromMinutes(2)).GetAwaiter().GetResult();
            else Task.Factory.StartNew(exercise,CancellationToken.None,TaskCreationOptions.None,new IndexInlinePoolScheduler()).WaitAsync(TimeSpan.FromMinutes(2)).GetAwaiter().GetResult();
        }
        IndexTranslateTranslationSession? owner=null;int checks=0;
        var trace=new IndexCallbackTrace((point,_)=>
        {
            if(point is not (IndexTranslateCheckpoint.BeforePrefill or IndexTranslateCheckpoint.Disposed))return;
            Check.Throws<InvalidOperationException>(()=>owner!.DisposeAsync(),"Core own-operation dispose guard");checks++;
            Check.Throws<InvalidOperationException>(()=>Task.Factory.StartNew(()=>owner!.DisposeAsync(),CancellationToken.None,TaskCreationOptions.None,new IndexInlinePoolScheduler()).GetAwaiter().GetResult(),"own-operation ExecutionContext through custom scheduler");checks++;
            if(point==IndexTranslateCheckpoint.BeforePrefill){Check.Throws<InvalidOperationException>(()=>owner!.Run(new("nested")),"CPU permit nested sync wait refused");Check.Throws<InvalidOperationException>(()=>owner!.Dispose(),"CPU permit sync dispose refused");checks+=2;}
        });
        owner=IndexTranslateTranslationSession.Create(model,new(){MaxNewTokens=1},trace);using(owner)owner.Run(new("Hello"));Check.Equal(6,checks,"all execution/disposal own-operation guards");
        Console.WriteLine("PASS UI/pool/custom-scheduler synchronous Run/Dispose, context restoration, CPU and own-operation guards");
    }
    private static IndexTranslateTranslationResult IndexCompleted(InferenceTask<IndexTranslateTranslationResult> task)
    {var result=task.Completion.GetAwaiter().GetResult();Check.Equal(InferenceTaskStatus.Completed,result.Status,result.Error?.Message??"Core completed");return result.Output!;}
    private sealed class IndexCallbackTrace(Action<IndexTranslateCheckpoint,int> callback):IIndexTranslateTrace
    {
        internal int Clears;
        public void Checkpoint(IndexTranslateCheckpoint checkpoint,int index)=>callback(checkpoint,index);
        public void LinearStateCleared(ReadOnlySpan<float> recurrent,ReadOnlySpan<float> convolution)
        {
            Check.Equal(IndexTranslateLinearState.RecurrentFloats,recurrent.Length,"actual recurrent allocation length");Check.Equal(IndexTranslateLinearState.ConvFloats,convolution.Length,"actual convolution allocation length");
            foreach(float value in recurrent)Check.Equal(0f,value,"cleared recurrent state");foreach(float value in convolution)Check.Equal(0f,value,"cleared convolution state");Clears++;
        }
    }
    private sealed class IndexRuntimeOwner(InferenceRuntime runtime):IDisposable
    {internal InferenceRuntime Value=>runtime;public void Dispose()=>runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();}
    private sealed class IndexRejectPostContext:SynchronizationContext
    {public override void Post(SendOrPostCallback callback,object? state)=>throw new InvalidOperationException("Synchronous bridge captured UI context.");}
    private sealed class IndexInlinePoolScheduler:TaskScheduler
    {
        protected override IEnumerable<Task> GetScheduledTasks()=>[];
        protected override void QueueTask(Task task)=>ThreadPool.QueueUserWorkItem(_=>TryExecuteTask(task));
        protected override bool TryExecuteTaskInline(Task task,bool queued)=>TryExecuteTask(task);
    }
}
