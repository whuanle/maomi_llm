using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using System.Collections.ObjectModel;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.RealModel.Tests;

internal static class OcrRecTests
{
    private static void Require(bool value, string message) { if (!value) throw new InvalidDataException(message); }
    internal static void Run(RealAssetContext context)
    {
        string modelPath=context.Model("gguf/rec-f32.gguf");
        RealAssetContext.VerifyFile(modelPath,11073792,"746e754d7e22c53661708a8e620f1c44d6da8d4fc963dd8281271db0b12300e7");
        string fixtureRoot=context.Fixture("real-models/ocr");
        string manifestPath=RealAssetContext.Resolve(fixtureRoot,"manifest.json");
        RealAssetContext.VerifyFile(manifestPath,new FileInfo(manifestPath).Length,"790c1d345f788b1fe964c48f41db0781af95bbb6711581450e7e788411174b15");
        using var manifest=JsonDocument.Parse(File.ReadAllBytes(manifestPath));
        var cases=manifest.RootElement.GetProperty("cases").EnumerateArray().Where(e=>e.GetProperty("key").GetString()!.StartsWith("line-",StringComparison.Ordinal)).ToArray();
        Require(cases.Length==12,"Six lines in each raw format are required.");
        var arrays=RealAssetContext.ReadJson(context.Asset("ocr/reference-binary/manifest.json"),AssetJsonContext.Default.ArrayEntryArray);
        float[] Read(string key) { var e=arrays.Single(e=>e.Name==key); return ReferenceArrays.ReadF32(context.Asset(e.Path),ReferenceArrays.ValidateShape(e.Path,e.Dtype,e.Shape,e.Bytes),e.Sha256); }
        using var dictionary=JsonDocument.Parse(File.ReadAllBytes(context.Asset("ocr/ctc-characters.json")));
        string[] chars=dictionary.RootElement.EnumerateArray().Select(x=>x.GetString()!).ToArray();
        List<CpuKernelOptions> modes=[new(){Mode=CpuKernelMode.Scalar,Fma=FmaMode.Disabled},new()];
        if(Avx2.IsSupported) { modes.Add(new(){Mode=CpuKernelMode.Avx2,Fma=FmaMode.Disabled}); if(Fma.IsSupported)modes.Add(new(){Mode=CpuKernelMode.Avx2,Fma=FmaMode.Required}); }
        foreach(var mode in modes)
        {
            var loader=ModuleComposition.CreateLoader(new(){MaxControlledBytes=256*1024*1024,CpuKernels=mode});
            var inference = new InferenceRuntime(loader.Budget, new() { WorkerCount = 2, MaxSessions = 4, MaxQueuedTasks = 4, MaxTerminalRecords = 4 });
            try
            {
            using(var model=loader.Load(modelPath))
            {
                Reject(()=>model.CreateMiniLmEmbeddingSession(),EngineError.UnsupportedProfile);
                Require(loader.Budget.ActiveSessions==0,"Wrong-kind session reserved a slot.");
                Trace trace=new();
                var session=inference.CreateSession(model,PpOcrV4Runtime.Adapter,new PpOcrV4RecProgram(trace));
                var fast = inference.CreatePpOcrV4RecSession(model);
                int distance=0,truthChars=0,exact=0;
                foreach(var e in cases)
                {
                    string key=e.GetProperty("key").GetString()!, format=e.GetProperty("pixel_format").GetString()!;
                    string rawPath=RealAssetContext.Resolve(fixtureRoot,e.GetProperty("path").GetString()!);
                    RealAssetContext.VerifyFile(rawPath,e.GetProperty("bytes").GetInt64(),e.GetProperty("sha256").GetString()!);
                    byte[] raw=File.ReadAllBytes(rawPath);
                    var image=new ImageView(raw,e.GetProperty("width").GetInt32(),e.GetProperty("height").GetInt32(),e.GetProperty("stride_bytes").GetInt32(),format=="Gray8"?ImagePixelFormat.Gray8:ImagePixelFormat.Rgb24);
                    trace.ExpectedInput=Read(key+".input"); trace.ExpectedOutput=Read(key+".probabilities"); trace.Nodes=0;
                    string? capture = Environment.GetEnvironmentVariable("MAOMI_OCR_CAPTURE");
                    trace.CapturePrefix = capture is null ? null : Path.Combine(capture, $"{key}-{format}-{mode.Mode}-{mode.Fma}");
                    var expected=Oracle(trace.ExpectedOutput,chars);
                    var snapshot = PpOcrV4ImageSnapshot.CopyFrom(in image);
                    var task = session.Submit(snapshot);
                    var completion = task.Completion.GetAwaiter().GetResult();
                    Require(completion.Status == InferenceTaskStatus.Completed && completion.Output is not null, $"Inference task failed: {completion.Error}");
                    Require(task.Snapshot.SessionId == session.SessionId && task.Snapshot.ModelInstanceId == model.InstanceId && session.Snapshot.CachedTokenCount == 0, "OCR task identity/cache mismatch.");
                    OcrRecResult actual=completion.Output!;
                    var optimized = fast.Submit(snapshot).Completion.GetAwaiter().GetResult();
                    Require(optimized.Output is { } result && result.Text == actual.Text &&
                        result.CharacterIds.SequenceEqual(actual.CharacterIds) && result.Probabilities.SequenceEqual(actual.Probabilities) &&
                        result.MeanConfidence == actual.MeanConfidence, $"Packed head mismatch {key}/{format}.");
                    Require(trace.Nodes==365&&trace.InputError<=1e-6&&trace.OutputError<=1e-4,$"Recognition full tensor gate {key}/{format}.");
                    Require(actual.Text==expected.Text&&actual.CharacterIds.SequenceEqual(expected.Ids),$"CTC text/ID mismatch {key}/{format}.");
                    Require(actual.Probabilities.Count==expected.Probabilities.Length&&Math.Abs(actual.MeanConfidence-expected.Confidence)<=1e-4,"CTC confidence definition.");
                    for(int i=0;i<expected.Probabilities.Length;i++)Require(Math.Abs(actual.Probabilities[i]-expected.Probabilities[i])<=1e-4,"Selected probability mismatch.");
                    string truth=e.GetProperty("truth").GetProperty("text").GetString()!;
                    int edit=Distance(truth,actual.Text);
                    if(format=="Gray8") { distance+=edit; truthChars+=truth.EnumerateRunes().Count(); if(edit==0)exact++; }
                    context.Output.WriteLine($"PASS ocr-rec {key} format={format} mode={mode.Mode}/{mode.Fma} prepared_dispatch={model.Kernels.Mode} pointwise={model.Kernels.Mode} values=265000 input_max_abs={trace.InputError:R} probability_max_abs={trace.OutputError:R} text=[{actual.Text}] ids=[{string.Join(',',actual.CharacterIds)}] mean_confidence={actual.MeanConfidence:R} edit_distance={edit}");
                }
                Require(distance==3&&truthChars==56&&exact==4,"Frozen semantic errors must remain visible.");
                context.Output.WriteLine($"ocr-rec quality mode={mode.Mode}/{mode.Fma} CER={distance/(double)truthChars:R} edits={distance} truth_characters={truthChars} exact={exact}/6 input_formats=2");
            }
            }
            finally { inference.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
            Require(loader.Budget.ReservedBytes==0&&loader.Budget.ActiveSessions==0&&loader.CpuScheduler.ActiveCompute==0,"Recognition cleanup.");
        }
        Batch(context, modelPath, fixtureRoot, cases);
        Lifecycle(context,modelPath,fixtureRoot,cases[0]); DictionaryMutations(context,modelPath);
        TaskLifecycle(context,modelPath,fixtureRoot,cases[0]).GetAwaiter().GetResult();
    }
    private static (string Text,int[] Ids,float[] Probabilities,float Confidence) Oracle(float[] probabilities,string[] characters)
    {
        List<int> ids=[]; List<float> selected=[]; int last=-1; string text="";
        for(int t=0;t<40;t++)
        {
            int best=0; for(int j=1;j<6625;j++)if(probabilities[t*6625+j]>probabilities[t*6625+best])best=j;
            if(best!=0&&best!=last) { ids.Add(best); selected.Add(probabilities[t*6625+best]); text+=characters[best]; } last=best;
        }
        return(text,ids.ToArray(),selected.ToArray(),selected.Count==0?0:(float)selected.Average(x=>(double)x));
    }
    private static int Distance(string a,string b)
    {
        var x=a.EnumerateRunes().ToArray();var y=b.EnumerateRunes().ToArray();int[] row=Enumerable.Range(0,y.Length+1).ToArray();
        for(int i=1;i<=x.Length;i++){int previous=row[0];row[0]=i;for(int j=1;j<=y.Length;j++){int old=row[j];row[j]=Math.Min(Math.Min(row[j]+1,row[j-1]+1),previous+(x[i-1]==y[j-1]?0:1));previous=old;}}
        return row[^1];
    }
    private static void Reject(Action action,EngineError code)
    {try{action();throw new InvalidDataException("Expected engine rejection.");}catch(EngineException e){Require(e.Code==code,$"Expected {code}, got {e.Code}.");}}
    private static void Cancel(Action action)
    {try{action();throw new InvalidDataException("Expected cancellation.");}catch(OperationCanceledException){}}
    private static void Batch(RealAssetContext context, string path, string root, JsonElement[] cases)
    {
        var loader = ModuleComposition.CreateLoader(new()
        {
            MaxControlledBytes = 256 << 20, MaxCpuConcurrency = 4, MaxSessions = 3
        });
        using var model = loader.Load(path);
        var budget = loader.Budget;
        long resident = budget.ReservedBytes;
        Reject(() => model.CreatePpOcrV4RecBatch(4), EngineError.BudgetExceeded);
        Cancel(() => model.CreatePpOcrV4RecBatch(2, new(true)));
        try
        {
            using var invalid = model.CreatePpOcrV4RecBatch(5);
            throw new InvalidDataException("Worker count exceeded the CPU budget.");
        }
        catch (ArgumentOutOfRangeException) { }
        Require(budget.ActiveSessions == 0 && budget.ReservedBytes == resident, "Batch construction leaked.");

        var images = new PpOcrV4ImageSnapshot[cases.Length];
        var expected = new OcrRecResult[cases.Length];
        using (var single = model.CreatePpOcrV4RecSession())
        for (int i = 0; i < cases.Length; i++)
        {
            var e = cases[i];
            var raw = File.ReadAllBytes(RealAssetContext.Resolve(root, e.GetProperty("path").GetString()!));
            var view = new ImageView(raw, e.GetProperty("width").GetInt32(), e.GetProperty("height").GetInt32(),
                e.GetProperty("stride_bytes").GetInt32(), e.GetProperty("pixel_format").GetString() == "Gray8"
                    ? ImagePixelFormat.Gray8 : ImagePixelFormat.Rgb24);
            images[i] = PpOcrV4ImageSnapshot.CopyFrom(in view);
            expected[i] = single.Run(in view);
        }
        using var batch = model.CreatePpOcrV4RecBatch(3);
        Require(batch.WorkerCount == 3 && budget.ActiveSessions == 3 && batch.Run(Array.Empty<PpOcrV4ImageSnapshot>()).Length == 0,
            "Batch session count or empty input.");
        var actual = batch.Run(images);
        for (int i = 0; i < images.Length; i++)
            Require(actual[i].Text == expected[i].Text && actual[i].CharacterIds.SequenceEqual(expected[i].CharacterIds)
                && actual[i].Probabilities.SequenceEqual(expected[i].Probabilities)
                && actual[i].MeanConfidence == expected[i].MeanConfidence, $"Batch output mismatch at {i}.");

        using var stop = new CancellationTokenSource();
        Cancel(() => batch.Run(images.Length, (i, token) =>
        {
            if (i == 0) stop.Cancel();
            return images[i].View;
        }, stop.Token));
        try
        {
            batch.Run(images.Length, (i, _) => i == 1 ? throw new IOException("injected") : images[i].View);
            throw new InvalidDataException("Batch reader failure was lost.");
        }
        catch (IOException e) when (e.Message == "injected") { }
        Require(loader.CpuScheduler.ActiveCompute == 0 && loader.CpuScheduler.ParallelOperations == 0,
            "Batch returned before joining workers.");
        loader.CpuScheduler.Execute(token =>
        {
            var nested = batch.Run(images.AsMemory(0, 2), token);
            Require(nested.Length == 2 && nested[1].Text == expected[1].Text, "Nested batch lost work.");
        });
        var seen = new int[images.Length];
        batch.ForEach(images.Length, (i, _) => images[i].View, (i, result) =>
        {
            Interlocked.Increment(ref seen[i]);
            if (i != 0) return;
            Reject(() => batch.Run(images), EngineError.SessionBusy);
            batch.Dispose();
        });
        Require(seen.All(n => n == 1), "Concurrent delivery lost or repeated a line.");
        try { batch.Run(images); throw new InvalidDataException("Batch accepted work after disposal."); }
        catch (ObjectDisposedException) { }
        Require(budget.ReservedBytes == resident && budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0,
            "Batch failed to return reserved resources.");
        context.Output.WriteLine("PASS ocr-rec batch order=12 formats=2 rollback cancellation recovery nested busy dispose");
    }

    private static void Lifecycle(RealAssetContext context,string path,string root,JsonElement e)
    {
        byte[] raw=File.ReadAllBytes(RealAssetContext.Resolve(root,e.GetProperty("path").GetString()!));
        int w=e.GetProperty("width").GetInt32(),h=e.GetProperty("height").GetInt32(),stride=e.GetProperty("stride_bytes").GetInt32();
        var loader=ModuleComposition.CreateLoader(new(){MaxControlledBytes=256*1024*1024});
        using(var model=loader.Load(path))
        {
            long resident=loader.Budget.ReservedBytes;
            using(var ct=new CancellationTokenSource())
            {
                Hook hook=new(){VisitAction=p=>{if(p==OcrRecCheckpoint.Constructing)ct.Cancel();}};
                Cancel(()=>PpOcrV4RecSession.Create(model,checkpoint:hook,ct:ct.Token));
                Require(loader.Budget.ActiveSessions==0&&loader.Budget.ReservedBytes==resident,"Construction cancellation leaked.");
            }
            try{ModuleComposition.InjectWorkspace(()=>PpOcrV4RecSession.Create(model),_=>throw new OutOfMemoryException("injected"));throw new InvalidDataException("Allocation failure did not propagate.");}catch(OutOfMemoryException){}
            Require(loader.Budget.ActiveSessions==0&&loader.Budget.ReservedBytes==resident,"Construction allocation failure leaked.");
            Hook checkpoint=new();Trace trace=new();using var session=PpOcrV4RecSession.Create(model,trace,checkpoint);
            OcrRecResult Run(CancellationToken ct=default){var im=new ImageView(raw,w,h,stride,ImagePixelFormat.Gray8);return session.Run(in im,ct);}
            OcrRecResult retained=Run();string text=retained.Text;int[] ids=retained.CharacterIds.ToArray();float[] probabilities=retained.Probabilities.ToArray();
            for(int stage=0;stage<7;stage++)
            {
                using var ct=new CancellationTokenSource();int current=stage;
                checkpoint.VisitAction=p=>{if(current==1&&p==OcrRecCheckpoint.AfterPreprocess||current==6&&p==OcrRecCheckpoint.BeforePublish)ct.Cancel();};
                checkpoint.RowAction=row=>{if(current==2&&row==7)ct.Cancel();};
                checkpoint.StepAction=step=>{if(current==5&&step==5)ct.Cancel();};
                trace.NodeAction=node=>{if(current==3&&node==100)ct.Cancel();};
                trace.OutputAction=()=>{if(current==4)ct.Cancel();};
                if(stage==0)ct.Cancel();
                trace.Nodes=0;Cancel(()=>Run(ct.Token));
                checkpoint.Clear();trace.NodeAction=null;trace.OutputAction=null;
                Require(Run().Text==text,"Fresh run after cancellation failed.");
                Require(loader.CpuScheduler.ActiveCompute==0&&loader.CpuScheduler.QueuedOperations==0,"CPU admission leaked after cancellation.");
            }
            checkpoint.VisitAction=p=>{if(p==OcrRecCheckpoint.AfterPreprocess)Reject(()=>Run(),EngineError.SessionBusy);};Run();checkpoint.Clear();
            long before=GC.GetAllocatedBytesForCurrentThread();Run();long allocated=GC.GetAllocatedBytesForCurrentThread()-before;
            Require(allocated<=4096,$"Warm recognition managed allocation exceeded explicit result/transient policy: {allocated}.");
            model.Dispose();Reject(()=>model.CreatePpOcrV4RecSession(),EngineError.ModelClosing);Require(Run().Text==text,"Old session must survive model closing.");
            session.Dispose();Reject(()=>Run(),EngineError.Disposed);
            Require(retained.Text==text&&retained.CharacterIds.SequenceEqual(ids)&&retained.Probabilities.SequenceEqual(probabilities),"Retained result changed after rerun/disposal.");
            context.Output.WriteLine($"PASS ocr-rec lifecycle cancellations=7 construction_cancel_and_failure=2 busy=SessionBusy model_closing_old_session=pass retained_snapshot=pass warm_managed_allocated={allocated} policy=caller_owned_result_and_bounded_text_transient graph_payload=3440640 preprocessing_scratch=46080 session_payload=3486720 session_allowance={model.Descriptor.EstimatedSessionWorkspaceBytes}");
        }
        Require(loader.Budget.ReservedBytes==0&&loader.Budget.ActiveSessions==0&&loader.CpuScheduler.ActiveCompute==0,"Lifecycle ledger did not return to zero.");
        ConcurrentDispose(path,raw,w,h,stride);
        context.Output.WriteLine("PASS ocr-rec concurrent_dispose_waits_for_active_borrow=pass final_budget_sessions_cpu=0");
    }
    private static void ConcurrentDispose(string path,byte[] raw,int w,int h,int stride)
    {
        var loader=ModuleComposition.CreateLoader(new(){MaxControlledBytes=256*1024*1024});using var model=loader.Load(path);
        using ManualResetEventSlim entered=new(),release=new(),disposeStarted=new();
        Hook hook=new(){VisitAction=p=>{if(p==OcrRecCheckpoint.AfterPreprocess){entered.Set();if(!release.Wait(TimeSpan.FromSeconds(30)))throw new InvalidDataException("Dispose test timeout.");}}};
        using var session=PpOcrV4RecSession.Create(model,checkpoint:hook);
        var work=Task.Run(()=>{var im=new ImageView(raw,w,h,stride,ImagePixelFormat.Gray8);return session.Run(in im);});
        Require(entered.Wait(TimeSpan.FromSeconds(30)),"Concurrent run did not reach checkpoint.");
        var disposer=Task.Run(()=>{disposeStarted.Set();session.Dispose();});
        Require(disposeStarted.Wait(TimeSpan.FromSeconds(30)),"Dispose did not start.");
        bool ClosingObserved()
        {
            try { var im=new ImageView(raw,w,h,stride,ImagePixelFormat.Gray8); session.Run(in im); return false; }
            catch(EngineException error) { if(error.Code==EngineError.Disposed)return true; if(error.Code==EngineError.SessionBusy)return false; throw; }
        }
        Require(SpinWait.SpinUntil(ClosingObserved,TimeSpan.FromSeconds(30)),"Dispose did not close admission while waiting for the borrow.");
        Require(!disposer.IsCompleted&&loader.Budget.ActiveSessions==1,"Dispose released active borrow.");release.Set();
        Task.WaitAll(work,disposer);Require(work.Result.Text=="猫咪智能助手","Concurrent dispose corrupted result.");
        model.Dispose();Require(loader.Budget.ReservedBytes==0&&loader.Budget.ActiveSessions==0,"Concurrent dispose leaked.");
    }
    private static void DictionaryMutations(RealAssetContext context,string path)
    {
        using var stream=RealAssetContext.OpenRead(path);var original=GgufReader.Read(stream);
        var source=original.Metadata["maomi.ctc_characters"];
        foreach(int mutation in Enumerable.Range(0,6))
        {
            var items=source.Items.ToArray();
            if(mutation==0)items=items[..^1];
            else if(mutation==1)items[0]=new(GgufValueType.String,"");
            else if(mutation==2)items[^1]=new(GgufValueType.String,"  ");
            else if(mutation==3)items[1]=new(GgufValueType.String,"\uD800");
            else if(mutation==4)items[1]=new(GgufValueType.UInt32,1U);
            else items[1]=new(GgufValueType.String,"wrong");
            GgufValue value=new(GgufValueType.Array,new ReadOnlyCollection<GgufValue>(items),GgufValueType.String);
            var metadata=original.Metadata.ToDictionary(x=>x.Key,x=>x.Value,StringComparer.Ordinal);metadata["maomi.ctc_characters"]=value;
            var doc=new GgufDocument(metadata,original.Tensors.ToArray(),[],original.DataOffset,original.KnownWeightBytes,original.Alignment,original.AccountedMetadataBytes);
            List<CapabilityIssue> issues=[];Require(ModuleComposition.ValidateOcr(doc,stream,issues,default) is null&&issues.Any(i=>i.Code==EngineError.InvalidModelSchema),"Malformed dictionary admitted before Run.");
        }
        context.Output.WriteLine("PASS ocr-rec dictionary mutations=6 strict_utf8_type_count_content_sha=pass");
    }
    private static async Task TaskLifecycle(RealAssetContext output, string path, string root, JsonElement fixture)
    {
        byte[] raw = File.ReadAllBytes(RealAssetContext.Resolve(root, fixture.GetProperty("path").GetString()!));
        var image = new ImageView(raw, fixture.GetProperty("width").GetInt32(), fixture.GetProperty("height").GetInt32(),
            fixture.GetProperty("stride_bytes").GetInt32(), ImagePixelFormat.Gray8);
        var input = PpOcrV4ImageSnapshot.CopyFrom(in image);
        var loader = ModuleComposition.CreateLoader(new() { MaxControlledBytes = 256 * 1024 * 1024, MaxCpuConcurrency = 2 });
        try
        {
            using var model = loader.Load(path);
            await using (var runtime = new InferenceRuntime(loader.Budget, new() { WorkerCount = 2, MaxSessions = 4, MaxQueuedTasks = 4, MaxTerminalRecords = 4 }))
            {
                Hook hook = new(); Trace trace = new();
                var a = runtime.CreateSession(model, PpOcrV4Runtime.Adapter, new PpOcrV4RecProgram(trace, hook));
                var b = runtime.CreatePpOcrV4RecSession(model);
                long idle = loader.Budget.ReservedBytes;
                Require(loader.Budget.ActiveSessions == 2, "Tasks must not create legacy sessions.");
                using ManualResetEventSlim entered = new(), release = new();
                hook.VisitAction = p => { if (p == OcrRecCheckpoint.AfterPreprocess) { entered.Set(); Require(release.Wait(TimeSpan.FromSeconds(60)), "Concurrency release timeout."); } };
                var first = a.Submit(input, new() { RequestId = "a" });
                try
                {
                    Require(entered.Wait(TimeSpan.FromSeconds(60)), "Task did not enter preprocessing.");
                    Reject(() => a.Submit(input), EngineError.SessionBusy);
                    var other = b.Submit(input, new() { RequestId = "b" });
                    var completed = await other.Completion.WaitAsync(TimeSpan.FromSeconds(60));
                    Require(completed.Status == InferenceTaskStatus.Completed && completed.Output!.Text == "猫咪智能助手", "Independent session did not complete.");
                    Require(first.TaskId != other.TaskId && first.Snapshot.SessionId == a.SessionId && other.Snapshot.SessionId == b.SessionId, "Concurrent result identity drift.");
                    first.Cancel(); Require(!first.Completion.IsCompleted && a.Snapshot.Busy, "Cancel released active task storage early.");
                }
                finally { release.Set(); }
                Require((await first.Completion).Status == InferenceTaskStatus.Cancelled && a.Snapshot.Revision == 0, "Cancelled task committed.");
                hook.Clear();
                for (int stage = 0; stage < 7; stage++)
                {
                    using var stop = new CancellationTokenSource(); int current = stage;
                    hook.RowAction = row => { if (current == 1 && row == 7) stop.Cancel(); };
                    hook.VisitAction = p => { if (current == 2 && p == OcrRecCheckpoint.AfterPreprocess || current == 6 && p == OcrRecCheckpoint.BeforePublish) stop.Cancel(); };
                    trace.NodeAction = node => { if (current == 3 && node == 100) stop.Cancel(); };
                    trace.OutputAction = () => { if (current == 4) stop.Cancel(); };
                    hook.StepAction = step => { if (current == 5 && step == 5) stop.Cancel(); };
                    trace.Nodes = 0; if (stage == 0) stop.Cancel();
                    long revision = a.Snapshot.Revision;
                    var failed = await a.Submit(input, cancellationToken: stop.Token).Completion;
                    Require(failed.Status == InferenceTaskStatus.Cancelled && failed.Output is null && a.Snapshot.Revision == revision, $"Task cancellation stage {stage} committed output.");
                    hook.Clear(); trace.NodeAction = null; trace.OutputAction = null;
                    var recovered = await a.Submit(input).Completion;
                    Require(recovered.Status == InferenceTaskStatus.Completed && recovered.Output!.Text == "猫咪智能助手", $"Task cancellation stage {stage} recovery failed.");
                    runtime.TrimIdleResources();
                    Require(runtime.RetainedInputBytes == 0 && runtime.ActiveTaskCount == 0 && !a.Snapshot.Busy && loader.CpuScheduler.ActiveCompute == 0 && loader.Budget.ReservedBytes == idle, "Cancelled/recovered task allowance did not roll back.");
                }
                hook.VisitAction = p => { if (p == OcrRecCheckpoint.AfterPreprocess) throw new InvalidOperationException("OCR injected operation failure"); };
                long beforeFailure = a.Snapshot.Revision;
                var fault = await a.Submit(input).Completion;
                Require(fault.Status == InferenceTaskStatus.Failed && fault.Error?.Reason == InferenceFailureReason.ProgramError && fault.Output is null && a.Snapshot.Revision == beforeFailure, "Operation exception committed.");
                hook.Clear();
                Require((await a.Submit(input).Completion).Status == InferenceTaskStatus.Completed, "Operation exception recovery failed.");

                entered.Reset(); release.Reset();
                hook.VisitAction = p => { if (p == OcrRecCheckpoint.AfterPreprocess) { entered.Set(); Require(release.Wait(TimeSpan.FromSeconds(60)), "Deadline release timeout."); } };
                var timed = a.Submit(input, new() { Timeout = TimeSpan.FromMilliseconds(200) });
                try
                {
                    Require(entered.Wait(TimeSpan.FromSeconds(60)), "Deadline task did not enter.");
                    Require(SpinWait.SpinUntil(() => timed.Snapshot.CancellationRequested, TimeSpan.FromSeconds(10)), "Deadline did not request cancellation.");
                    Require(!timed.Completion.IsCompleted, "Timeout released a running operation early.");
                }
                finally { release.Set(); }
                var timeoutResult = await timed.Completion;
                Require(timeoutResult.Status == InferenceTaskStatus.TimedOut && timeoutResult.Output is null, "Timeout published output.");
                hook.Clear();
                Require((await a.Submit(input).Completion).Status == InferenceTaskStatus.Completed, "Timeout recovery failed.");

                model.Dispose();
                Reject(() => runtime.CreatePpOcrV4RecSession(model), EngineError.ModelClosing);
                Require((await b.Submit(input).Completion).Status == InferenceTaskStatus.Completed, "Core lease did not retain closing model.");
                entered.Reset(); release.Reset();
                hook.VisitAction = p => { if (p == OcrRecCheckpoint.AfterPreprocess) { entered.Set(); Require(release.Wait(TimeSpan.FromSeconds(60)), "Close release timeout."); } };
                var closingTask = a.Submit(input);
                Task closing;
                try
                {
                    Require(entered.Wait(TimeSpan.FromSeconds(60)), "Close task did not enter.");
                    closing = a.DisposeAsync().AsTask();
                    Require(!closing.IsCompleted && loader.Budget.ActiveSessions == 2, "Session close released active storage.");
                    Reject(() => a.Submit(input), EngineError.Disposed);
                }
                finally { release.Set(); }
                await closing;
                Require((await closingTask.Completion).Status == InferenceTaskStatus.Cancelled, "Session close published output.");
                Require((await b.Submit(input).Completion).Status == InferenceTaskStatus.Completed, "Closing one session corrupted another.");
            }
            Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0, "Task lifecycle final resources are not zero.");
            output.Output.WriteLine("PASS ocr-rec inference lifecycle parallel_sessions=2 busy identities cancellation_stages=7 rollback recovery exception timeout close model_lease final_resources=0");
        }
        finally { loader.CpuScheduler.Dispose(); }
        await QueuedTasks(path, input);
        output.Output.WriteLine("PASS ocr-rec inference queued_cancel queued_timeout runtime_close admission_input_workspace_state rollback final_resources=0");
    }

    private static async Task QueuedTasks(string path, PpOcrV4ImageSnapshot input)
    {
        var loader = ModuleComposition.CreateLoader(new() { MaxControlledBytes = 256 * 1024 * 1024 });
        try
        {
            using (var model = loader.Load(path))
            {
                Hook hook = new();
                using ManualResetEventSlim entered = new(), release = new();
                hook.VisitAction = p => { if (p == OcrRecCheckpoint.AfterPreprocess) { entered.Set(); Require(release.Wait(TimeSpan.FromSeconds(60)), "Queue release timeout."); } };
                await using (var runtime = new InferenceRuntime(loader.Budget, new() { WorkerCount = 1, MaxSessions = 3, MaxQueuedTasks = 3, MaxTerminalRecords = 2 }))
                {
                    var a = runtime.CreateSession(model, PpOcrV4Runtime.Adapter, new PpOcrV4RecProgram(null, hook));
                    var b = runtime.CreatePpOcrV4RecSession(model);
                    var running = a.Submit(input);
                    try
                    {
                        Require(entered.Wait(TimeSpan.FromSeconds(60)), "Queue blocker did not enter.");
                        var queued = b.Submit(input);
                        Reject(() => b.Submit(input), EngineError.SessionBusy);
                        Require(queued.Snapshot.Status == InferenceTaskStatus.Queued, "Expected queued OCR task.");
                        queued.Cancel();
                        Require((await queued.Completion).Status == InferenceTaskStatus.Cancelled && b.Snapshot.Revision == 0 && !b.Snapshot.Busy, "Queued cancellation did not roll back.");
                        var timed = b.Submit(input, new() { Timeout = TimeSpan.FromMilliseconds(20) });
                        Require((await timed.Completion.WaitAsync(TimeSpan.FromSeconds(10))).Status == InferenceTaskStatus.TimedOut && b.Snapshot.Revision == 0, "Queued deadline did not roll back.");
                        running.Cancel();
                    }
                    finally { release.Set(); }
                    Require((await running.Completion).Status == InferenceTaskStatus.Cancelled, "Queue blocker cancellation failed.");
                    Require((await b.Submit(input).Completion).Status == InferenceTaskStatus.Completed, "Queue recovery failed.");
                    // Runtime shutdown must cancel both an active operation and its queued peer and join cleanup.
                    entered.Reset(); release.Reset();
                    var active = a.Submit(input);
                    Task close;
                    try
                    {
                        Require(entered.Wait(TimeSpan.FromSeconds(60)), "Runtime close blocker did not enter.");
                        var queued = b.Submit(input);
                        close = runtime.DisposeAsync().AsTask();
                        Require((await queued.Completion).Status == InferenceTaskStatus.Cancelled && !close.IsCompleted, "Runtime close did not cancel queued/join active work.");
                    }
                    finally { release.Set(); }
                    await close;
                    Require((await active.Completion).Status == InferenceTaskStatus.Cancelled && runtime.RetainedInputBytes == 0 && runtime.SessionCount == 0, "Runtime close leaked tasks.");
                }
                foreach (int limit in new[] { 0, 1, 2 })
                {
                    await using var runtime = new InferenceRuntime(loader.Budget, new()
                    {
                        MaxSessions = 1, MaxQueuedTasks = 0, MaxTerminalRecords = 0,
                        MaxRetainedInputBytes = limit == 0 ? input.RetainedBytes - 1 : 16 * 1024 * 1024,
                        MaxWorkspaceBytes = limit == 1 ? 3486719 : 3486720,
                        MaxOperationStateBytes = limit == 2 ? 5119 : 5120
                    });
                    var session = runtime.CreatePpOcrV4RecSession(model);
                    long before = loader.Budget.ReservedBytes;
                    Reject(() => session.Submit(input), EngineError.BudgetExceeded);
                    Require(loader.Budget.ReservedBytes == before && runtime.RetainedInputBytes == 0 && runtime.ActiveTaskCount == 0 && !session.Snapshot.Busy && session.Snapshot.Revision == 0, "Resource admission failure leaked.");
                }
                await using (var runtime = new InferenceRuntime(loader.Budget, new() { MaxSessions = 1, MaxQueuedTasks = 0, MaxTerminalRecords = 0 }))
                {
                    var session = runtime.CreatePpOcrV4RecSession(model);
                    long idle = loader.Budget.ReservedBytes;
                    using (loader.Budget.Reserve(256L * 1024 * 1024 - idle - input.RetainedBytes - new PpOcrV4RecProgram().OperationStateBytes - 65536))
                    {
                        Reject(() => session.Submit(input), EngineError.BudgetExceeded);
                        Require(!session.Snapshot.Busy && session.Snapshot.Revision == 0 && runtime.RetainedInputBytes == 0 && runtime.ActiveTaskCount == 0,
                            "Worker scratch refusal retained input/writer.");
                    }
                    Require(loader.Budget.ReservedBytes == idle, "Worker scratch refusal leaked its allowance.");
                    Require((await session.Submit(input).Completion).Status == InferenceTaskStatus.Completed, "Scratch refusal recovery failed.");
                    runtime.TrimIdleResources();
                    Require(loader.Budget.ReservedBytes == idle, "Scratch recovery did not return its arena.");
                }
            }
            Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0, "Queue/admission final resources are not zero.");
        }
        finally { loader.CpuScheduler.Dispose(); }
    }
    private sealed class Hook:IOcrRecCheckpoint
    {
        internal Action<OcrRecCheckpoint>? VisitAction;internal Action<int>? RowAction,StepAction;
        public void Visit(OcrRecCheckpoint p)=>VisitAction?.Invoke(p);public void Row(int y)=>RowAction?.Invoke(y);public void Step(int t)=>StepAction?.Invoke(t);
        internal void Clear(){VisitAction=null;RowAction=null;StepAction=null;}
    }
    private sealed class Trace:IOcrRecTrace
    {
        internal float[]? ExpectedInput,ExpectedOutput;internal double InputError,OutputError;internal int Nodes;internal Action<int>? NodeAction;internal Action? OutputAction;
        internal string? CapturePrefix;
        private void Capture(string suffix, ReadOnlySpan<float> values)
        {
            if (CapturePrefix is null) return;
            Directory.CreateDirectory(Path.GetDirectoryName(CapturePrefix)!);
            File.WriteAllBytes(CapturePrefix + suffix, System.Runtime.InteropServices.MemoryMarshal.AsBytes(values).ToArray());
        }
        public void Input(ReadOnlySpan<float> values){InputError=Error(values,ExpectedInput);Capture(".input.f32", values);}
        public void Probabilities(ReadOnlySpan<float> values){OutputError=Error(values,ExpectedOutput);Capture(".probabilities.f32", values);OutputAction?.Invoke();}
        public void Node(string name,ReadOnlySpan<float> values){Nodes++;NodeAction?.Invoke(Nodes);}
        private static double Error(ReadOnlySpan<float> actual,float[]? expected)
        {double error=0;if(expected is not null)Require(actual.Length==expected.Length,"Trace shape.");for(int i=0;i<actual.Length;i++){Require(float.IsFinite(actual[i]),"Nonfinite complete neural output.");if(expected is not null)error=Math.Max(error,Math.Abs((double)actual[i]-expected[i]));}return error;}
    }
}




