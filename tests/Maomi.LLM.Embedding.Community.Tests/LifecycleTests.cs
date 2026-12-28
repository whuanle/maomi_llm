using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Encoders;
using Maomi.LLM.Runtime.State;
using static Maomi.LLM.Embedding.Community.Tests.FamilyHost;

namespace Maomi.LLM.Embedding.Community.Tests;

internal static class LifecycleTests
{
    private sealed class Observer : IEncoderObserver, IDisposable
    {
        internal readonly ManualResetEventSlim Arrived = new(), Release = new();
        internal bool Enabled = true, Fail;
        public void Tokens(ReadOnlySpan<int> ids, bool truncated) { }
        public void Hidden(int layer, ReadOnlySpan<float> values, int tokens, int width)
        {
            if (layer != 0) return;
            if (Enabled) { Arrived.Set(); if (!Release.Wait(Watchdog)) throw new TimeoutException("Family lifecycle barrier."); }
            if (Fail) throw new InvalidDataException("Injected observer/model operation failure.");
        }
        internal void Open() { Enabled = false; Release.Set(); }
        internal void Reset() { Arrived.Reset(); Release.Reset(); Enabled = true; }
        internal void Wait() { if (!Arrived.Wait(Watchdog)) throw new TimeoutException("Family lifecycle arrival."); }
        public void Dispose() { Release.Set(); Arrived.Dispose(); Release.Dispose(); }
    }
    internal static void Run(string root, string id, bool packed = false)
    {
        // In packed mode both sessions first touch the same model-level
        // panels. Cancelling one session must not poison the other or retries.
        var options = Options();
        if (packed) options = options with { CpuKernels = new() { AllowFp32Accumulation = true } };
        var loader = Loader(id, options);
        using var model = loader.Load(Path.Combine(root, id));
        var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxQueuedTasks = 2, MaxSessions = 8, MaxTerminalRecords = 8 });
        using var aGate = new Observer(); using var bGate = new Observer();
        string input = packed ? ReloadTests.Input : "hello world";
        EmbeddingResult? retained = null;
        try
        {
            var first = runtime.CreateSession(model, Adapter(id), FamilyHost.Program(model, id, observer: aGate));
            var second = runtime.CreateSession(model, Adapter(id), FamilyHost.Program(model, id, observer: bGate));
            Require(loader.Budget.ActiveSessions == 2 && loader.Budget.ReservedBytes - model.ControlledBytes < 65536, "Idle legacy workspace/slot double counting.");
            var a = first.Submit(input, new() { Streaming = true, RequestId = "cancelled-request" });
            var b = second.Submit(input);
            try
            {
                aGate.Wait(); bGate.Wait();
                Require(loader.CpuScheduler.ActiveCompute == 2 && loader.Budget.ActiveSessions == 2, "Sessions failed to overlap on exactly two permits/slots.");
                Code(() => first.Submit("busy"), EngineError.SessionBusy);
                Require(a.TaskId != b.TaskId && a.Snapshot.SessionId != b.Snapshot.SessionId && a.Snapshot.SequenceId != b.Snapshot.SequenceId && a.Snapshot.ModelInstanceId == model.InstanceId, "Task identities.");
                a.Cancel(); Require(a.Snapshot.CancellationRequested && !a.Completion.IsCompleted, "Cancel released running operation.");
                bGate.Open(); var done = Join(b.Completion);
                Require(done.Status == InferenceTaskStatus.Completed && done.Output is not null, "Independent session progress."); retained = done.Output;
            }
            finally { aGate.Open(); bGate.Open(); }
            Require(Join(a.Completion).Status == InferenceTaskStatus.Cancelled && first.Snapshot.Revision == 0, "Cancel committed.");
            Require(runtime.ActiveTaskCount == 0 && runtime.RetainedInputBytes == 0, "Task/input allowance leak.");
            var events = ReadEvents(a).GetAwaiter().GetResult();
            Require(events.Count == 1 && events[0].IsTerminal && events[0].Status == InferenceTaskStatus.Cancelled && events[0].TaskId == a.TaskId, "Terminal event identity.");
            aGate.Fail = true; var failed = Join(first.Submit("hello").Completion);
            Require(failed.Status == InferenceTaskStatus.Failed && failed.Error?.Reason == InferenceFailureReason.ProgramError && failed.Output is null && first.Snapshot.Revision == 0, "Exception did not roll back.");
            aGate.Fail = false;
            var recovered = Join(first.Submit(input).Completion);
            Require(recovered.Status == InferenceTaskStatus.Completed && recovered.Output!.Vector.SequenceEqual(retained!.Vector), "Error/cancel recovery.");
            Code(() => first.Submit("stale", new() { ExpectedRevision = 0 }), EngineError.StaleSessionRevision);
            var sequence = first.SequenceId; first.ResetSession(); Require(first.SequenceId != sequence && first.Snapshot.CachedTokenCount == 0, "Stateless reset.");
            var convenience = Async(runtime, model, id);
            try { Require(Join(convenience.Submit(input).Completion).Output!.Vector.SequenceEqual(retained!.Vector), "Public async extension parity."); }
            finally { Join(convenience.DisposeAsync()); }
            long beforeKv = loader.Budget.ReservedBytes;
            Expect<ArgumentException>(() => Async(runtime, model, id, sessionOptions: new() { KvCacheLayout = new(1, 1, 1, 4, KvCacheElementType.Float32, 1) }));
            Require(loader.Budget.ReservedBytes == beforeKv && loader.Budget.ActiveSessions == 2, "Invalid KV layout acquired resources.");
            var prefixed = Async(runtime, model, id, new() { Role = EncoderTextRole.Query });
            try
            {
                Require(Join(prefixed.Submit("hello").Completion).Status == InferenceTaskStatus.Completed, "Prefix warmup.");
                string oversized = new('x', 1_000_000); long beforeAllocation = GC.GetTotalAllocatedBytes(true);
                var rejected = Join(prefixed.Submit(oversized).Completion);
                long allocated = GC.GetTotalAllocatedBytes(true) - beforeAllocation;
                Require(rejected.Status == InferenceTaskStatus.Failed && rejected.Error?.Code == EngineError.InputLimitExceeded,
                    "Oversized prefix input did not reject.");
                Require(allocated < 500_000, $"Prefix rejection copied oversized input: {allocated} bytes.");
                Require(Join(prefixed.Submit("hello").Completion).Status == InferenceTaskStatus.Completed, "Oversized prefix recovery.");
            }
            finally { Join(prefixed.DisposeAsync()); }

            using (var sync = Sync(model, id))
            {
                Require(sync.Run(input).Vector.SequenceEqual(retained!.Vector), "Sync/task numeric parity.");
                loader.CpuScheduler.Execute(_ => Expect<InvalidOperationException>(() => sync.Run("nested")));
                using var token = new CancellationTokenSource(); token.Cancel();
                Require(Expect<OperationCanceledException>(() => sync.Run("hello", token.Token)).CancellationToken == token.Token, "Facade cancellation token.");
                Expect<ArgumentException>(() => sync.Run("\ud800"));
                Code(() => sync.Run(new string('x', 65537)), EngineError.InputLimitExceeded);
                Require(sync.Run("").TokenCount == 2, "Empty raw input.");
            }
            var strict = runtime.CreateSession(model, Adapter(id), FamilyHost.Program(model, id, new() { RejectTruncation = true }));
            try
            {
                string excess = string.Join(' ', Enumerable.Repeat(id.Contains("-zh-", StringComparison.Ordinal) ? "中" : "hello", 511));
                var rejected = Join(strict.Submit(excess).Completion);
                Require(rejected.Status == InferenceTaskStatus.Failed && rejected.Error?.Code == EngineError.InputLimitExceeded && strict.Snapshot.Revision == 0, "Strict truncation rollback.");
                Require(Join(strict.Submit("hello").Completion).Status == InferenceTaskStatus.Completed, "Strict rejection recovery.");
            }
            finally { Join(strict.DisposeAsync()); }
            WorkspaceBudget(model, loader.Budget, id);

            aGate.Reset(); var timeout = first.Submit("hello", new() { Timeout = TimeSpan.FromSeconds(1) });
            try
            {
                aGate.Wait(); Require(SpinWait.SpinUntil(() => timeout.Snapshot.CancellationRequested, Watchdog), "Running deadline.");
                Require(!timeout.Completion.IsCompleted, "Deadline released unjoined work.");
            }
            finally { aGate.Open(); }
            Require(Join(timeout.Completion).Status == InferenceTaskStatus.TimedOut, "Timeout terminal.");

            aGate.Reset(); var closing = first.Submit("hello"); aGate.Wait();
            ValueTask close = first.DisposeAsync();
            try
            {
                Require(closing.Snapshot.CancellationRequested && !close.IsCompleted, "Close failed to cancel/join.");
                Code(() => first.Submit("closed"), EngineError.Disposed);
                model.Dispose(); Code(() => runtime.CreateSession(model, Adapter(id), FamilyHost.Program(model, id)), EngineError.ModelClosing);
                Require(Join(second.Submit("hello").Completion).Status == InferenceTaskStatus.Completed, "Existing lease after model close.");
            }
            finally { aGate.Open(); }
            Require(Join(closing.Completion).Status == InferenceTaskStatus.Cancelled, "Close published result.");
            Join(close); Join(second.DisposeAsync());
        }
        finally { aGate.Open(); bGate.Open(); Join(runtime.DisposeAsync()); model.Dispose(); }
        Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0 && loader.CpuScheduler.QueuedOperations == 0, "Final resources not zero.");
        Require(retained is not null && retained.Vector.All(float.IsFinite), "Owned snapshot after disposal.");
        loader.CpuScheduler.Execute(_ => { }); loader.CpuScheduler.Dispose();
        QueueAndRuntimeClose(root,id);
        Console.WriteLine($"PASS lifecycle {id} overlap=2 Busy/IDs/cancel/error/recovery/timeout/close/budget/snapshots resources=0");
    }
    private static void QueueAndRuntimeClose(string root,string id)
    {
        var loader=Loader(id);using var model=loader.Load(Path.Combine(root,id));
        var runtime=model.CreateInferenceRuntime(new(){WorkerCount=1,MaxQueuedTasks=1,MaxSessions=2,MaxTerminalRecords=0});
        using var gate=new Observer();
        try
        {
            var first=runtime.CreateSession(model,Adapter(id),FamilyHost.Program(model,id,observer:gate));
            var second=Async(runtime,model,id);
            var running=first.Submit("hello world");gate.Wait();
            try
            {
                var queued=second.Submit("queued request");queued.Cancel();
                Require(Join(queued.Completion).Status==InferenceTaskStatus.Cancelled&&!second.Snapshot.Busy&&second.Snapshot.Revision==0,"Queued cancel failed to release writer.");
                using var cancelled=new CancellationTokenSource();cancelled.Cancel();
                Require(Join(second.Submit("pre-cancelled",cancellationToken:cancelled.Token).Completion).Status==InferenceTaskStatus.Cancelled,"Pre-cancelled task.");
                var deadline=second.Submit("queued deadline",new(){Timeout=TimeSpan.FromSeconds(1)});
                Require(Join(deadline.Completion).Status==InferenceTaskStatus.TimedOut&&second.Snapshot.Revision==0,"Queued timeout rollback.");
                var queuedClose=second.Submit("close queued");
                ValueTask closing=runtime.DisposeAsync();
                Require(SpinWait.SpinUntil(()=>running.Snapshot.CancellationRequested,Watchdog)&&!closing.IsCompleted,"Runtime did not cancel/join running work.");
                Code(()=>second.Submit("closed"),EngineError.Disposed);
                Require(Join(queuedClose.Completion).Status==InferenceTaskStatus.Cancelled,"Runtime queue close.");
                gate.Open();Join(closing);
                Require(Join(running.Completion).Status==InferenceTaskStatus.Cancelled,"Runtime running close.");
            }
            finally{gate.Open();}
        }
        finally{gate.Open();Join(runtime.DisposeAsync());model.Dispose();}
        Require(loader.Budget.ReservedBytes==0&&loader.Budget.ActiveSessions==0&&loader.CpuScheduler.ActiveCompute==0&&loader.CpuScheduler.QueuedOperations==0,"Queue/runtime final ledger.");
        loader.CpuScheduler.Dispose();
    }
    private static void WorkspaceBudget(LoadedModel model, MemoryBudget budget, string id)
    {
        var program = FamilyHost.Program(model, id);
        var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 0, MaxSessions = 1, MaxTerminalRecords = 0 });
        try
        {
            var session = runtime.CreateSession(model, Adapter(id), program); long idle = budget.ReservedBytes;
            long task = 2048 + program.OperationStateBytes + 24 + "hello".Length * 2;
            using (var pressure = budget.Reserve(budget.CapacityBytes - idle - task - program.GetWorkspaceBytes("hello") - 128 + 1))
            {
                long reserved = budget.ReservedBytes;
                Code(() => session.Submit("hello"), EngineError.BudgetExceeded);
                Require(budget.ReservedBytes == reserved && !session.Snapshot.Busy && session.Snapshot.Revision == 0 && runtime.RetainedInputBytes == 0, "Scratch rejection did not roll back.");
            }
            Require(Join(session.Submit("hello").Completion).Status == InferenceTaskStatus.Completed, "Scratch rejection recovery.");
        }
        finally { Join(runtime.DisposeAsync()); }
    }
    internal static void Mixed(string root)
    {
        var options = Options(); var budget = new MemoryBudget(options.MaxControlledBytes, options.MaxSessions, options.MaxCpuConcurrency, options.MaxQueuedCompute);
        var firstLoader = Loader("all-mpnet-base-v2", options, budget); var secondLoader = Loader("multilingual-e5-small", options, budget);
        using var firstModel = firstLoader.Load(Path.Combine(root, "all-mpnet-base-v2"));
        using var secondModel = secondLoader.Load(Path.Combine(root, "multilingual-e5-small"));
        var runtime = firstModel.CreateInferenceRuntime(new() { WorkerCount = 2, MaxSessions = 2, MaxQueuedTasks = 0, MaxTerminalRecords = 0 });
        using var aGate = new Observer(); using var bGate = new Observer();
        try
        {
            var first = runtime.CreateSession(firstModel, Adapter("all-mpnet-base-v2"), FamilyHost.Program(firstModel, "all-mpnet-base-v2", observer: aGate));
            var second = runtime.CreateSession(secondModel, Adapter("multilingual-e5-small"), FamilyHost.Program(secondModel, "multilingual-e5-small", new() { Role = EncoderTextRole.Query }, bGate));
            var a = first.Submit("猫咪喜欢阳光"); var b = second.Submit("How do cats sleep?");
            try
            {
                aGate.Wait(); bGate.Wait(); Require(budget.CpuScheduler.ActiveCompute == 2 && budget.ActiveSessions == 2, "Mixed-family budget/CPU duplication.");
                Require(a.Snapshot.ModelInstanceId != b.Snapshot.ModelInstanceId && a.TaskId != b.TaskId, "Mixed model/task identity.");
            }
            finally { aGate.Open(); bGate.Open(); }
            Require(Join(a.Completion).Output?.Vector.Count == 768 && Join(b.Completion).Output?.Vector.Count == 384, "Mixed widths or results crossed.");
        }
        finally { aGate.Open(); bGate.Open(); Join(runtime.DisposeAsync()); firstModel.Dispose(); secondModel.Dispose(); }
        Require(budget.ReservedBytes == 0 && budget.ActiveSessions == 0 && budget.CpuScheduler.ActiveCompute == 0, "Mixed-family final resources.");
        budget.CpuScheduler.Dispose();
        Console.WriteLine("PASS mixed-family shared-budget/shared-runtime MPNet768+Multilingual384 overlap=2 resources=0");
    }
    private static T Expect<T>(Action action) where T : Exception
    { try { action(); } catch (T e) { return e; } throw new InvalidDataException("Expected " + typeof(T).Name); }
    private static async Task<List<InferenceEvent>> ReadEvents(InferenceTask<EmbeddingResult> task)
    { List<InferenceEvent> events = []; await foreach (var item in task.Events) events.Add(item); return events; }
}
