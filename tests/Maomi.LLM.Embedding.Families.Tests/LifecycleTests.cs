using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.Bert;
using Maomi.LLM.Runtime.State;
using static Maomi.LLM.Embedding.Families.Tests.FamilyHost;

namespace Maomi.LLM.Embedding.Families.Tests;

internal static class LifecycleTests
{
    private sealed class Observer : IBertEmbeddingObserver, IDisposable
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
    internal static void Run(string root, string id)
    {
        CheckEncoderThreads(root, id);
        var loader = Loader(id);
        using var model = loader.Load(Path.Combine(root, id));
        var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxQueuedTasks = 2, MaxSessions = 8, MaxTerminalRecords = 8 });
        using var aGate = new Observer(); using var bGate = new Observer();
        EmbeddingResult? retained = null;
        try
        {
            var first = runtime.CreateSession(model, Adapter(id), FamilyHost.Program(model, id, observer: aGate));
            var second = runtime.CreateSession(model, Adapter(id), FamilyHost.Program(model, id, observer: bGate));
            Require(loader.Budget.ActiveSessions == 2 && loader.Budget.ReservedBytes - model.ControlledBytes < 65536, "Idle legacy workspace/slot double counting.");
            var a = first.Submit("hello world", new() { Streaming = true, RequestId = "cancelled-request" });
            var b = second.Submit("hello world");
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
            var recovered = Join(first.Submit("hello world").Completion);
            Require(recovered.Status == InferenceTaskStatus.Completed && recovered.Output!.Vector.SequenceEqual(retained!.Vector), "Error/cancel recovery.");
            Code(() => first.Submit("stale", new() { ExpectedRevision = 0 }), EngineError.StaleSessionRevision);
            var sequence = first.SequenceId; first.ResetSession(); Require(first.SequenceId != sequence && first.Snapshot.CachedTokenCount == 0, "Stateless reset.");
            var convenience = Async(runtime, model, id);
            try { Require(Join(convenience.Submit("hello world").Completion).Output!.Vector.SequenceEqual(retained!.Vector), "Public async extension parity."); }
            finally { Join(convenience.DisposeAsync()); }
            long beforeKv = loader.Budget.ReservedBytes;
            Expect<ArgumentException>(() => Async(runtime, model, id, sessionOptions: new() { KvCacheLayout = new(1, 1, 1, 4, KvCacheElementType.Float32, 1) }));
            Require(loader.Budget.ReservedBytes == beforeKv && loader.Budget.ActiveSessions == 2, "Invalid KV layout acquired resources.");
            var prefixed = Async(runtime, model, id, new() { Role = EmbeddingTextRole.Query });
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
                Require(sync.Run("hello world").Vector.SequenceEqual(retained!.Vector), "Sync/task numeric parity.");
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
        Console.WriteLine($"PASS lifecycle {id} overlap=2 Busy/IDs/cancel/error/recovery/timeout/close/budget/snapshots resources=0");
    }

    private static void CheckEncoderThreads(string root, string id)
    {
        var loader = Loader(id, Options(cpus: 4));
        using var cpu = loader.CpuScheduler;
        using (var model = loader.Load(Path.Combine(root, id)))
        {
            try
            {
                using var invalid = Sync(model, id, new() { MaxProjectionThreads = 0 });
                throw new InvalidDataException("Zero encoder thread limit accepted.");
            }
            catch (ArgumentOutOfRangeException) { }
            using var serial = Sync(model, id, new() { MaxProjectionThreads = 1 });
            using var shared = Sync(model, id, new() { MaxProjectionThreads = 3 });
            const string text = "The train from London arrives at noon and the next train leaves at three.";
            var reference = serial.Run(text);
            Require(cpu.HighWaterCompute == 1, "Explicit serial encoder used spare CPU permits.");
            try
            {
                shared.Run(text, new CancellationToken(true));
                throw new InvalidDataException("Encoder ignored cancellation.");
            }
            catch (OperationCanceledException) { }
            Require(reference.Vector.SequenceEqual(shared.Run(text).Vector), id + " parallel retry changed output.");
            foreach (var input in new[] { "Hi", string.Join(" ", Enumerable.Repeat(text, 5)) })
                Require(serial.Run(input).Vector.SequenceEqual(shared.Run(input).Vector), id + " partition changed output.");
            if (model.Kernels.Mode == Maomi.LLM.Runtime.Execution.CpuKernelMode.Avx2)
                Require(cpu.HighWaterCompute is > 1 and <= 3, "Encoder thread limit violated.");
        }
        Require(cpu.ActiveCompute == 0 && loader.Budget.ReservedBytes == 0, "Encoder leaked CPU or memory.");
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
        var firstLoader = Loader("bge-small-zh-v1.5", options, budget); var secondLoader = Loader("e5-small-v2", options, budget);
        using var firstModel = firstLoader.Load(Path.Combine(root, "bge-small-zh-v1.5"));
        using var secondModel = secondLoader.Load(Path.Combine(root, "e5-small-v2"));
        var runtime = firstModel.CreateInferenceRuntime(new() { WorkerCount = 2, MaxSessions = 2, MaxQueuedTasks = 0, MaxTerminalRecords = 0 });
        using var aGate = new Observer(); using var bGate = new Observer();
        try
        {
            var first = runtime.CreateSession(firstModel, Adapter("bge-small-zh-v1.5"), FamilyHost.Program(firstModel, "bge-small-zh-v1.5", observer: aGate));
            var second = runtime.CreateSession(secondModel, Adapter("e5-small-v2"), FamilyHost.Program(secondModel, "e5-small-v2", new() { Role = EmbeddingTextRole.Query }, bGate));
            var a = first.Submit("猫咪喜欢阳光"); var b = second.Submit("How do cats sleep?");
            try
            {
                aGate.Wait(); bGate.Wait(); Require(budget.CpuScheduler.ActiveCompute == 2 && budget.ActiveSessions == 2, "Mixed-family budget/CPU duplication.");
                Require(a.Snapshot.ModelInstanceId != b.Snapshot.ModelInstanceId && a.TaskId != b.TaskId, "Mixed model/task identity.");
            }
            finally { aGate.Open(); bGate.Open(); }
            Require(Join(a.Completion).Output?.Vector.Count == 512 && Join(b.Completion).Output?.Vector.Count == 384, "Mixed widths or results crossed.");
        }
        finally { aGate.Open(); bGate.Open(); Join(runtime.DisposeAsync()); firstModel.Dispose(); secondModel.Dispose(); }
        Require(budget.ReservedBytes == 0 && budget.ActiveSessions == 0 && budget.CpuScheduler.ActiveCompute == 0, "Mixed-family final resources.");
        budget.CpuScheduler.Dispose();
        Console.WriteLine("PASS mixed-family shared-budget/shared-runtime Chinese512+English384 overlap=2 resources=0");
    }
    private static T Expect<T>(Action action) where T : Exception
    { try { action(); } catch (T e) { return e; } throw new InvalidDataException("Expected " + typeof(T).Name); }
    private static async Task<List<InferenceEvent>> ReadEvents(InferenceTask<EmbeddingResult> task)
    { List<InferenceEvent> events = []; await foreach (var item in task.Events) events.Add(item); return events; }
}
