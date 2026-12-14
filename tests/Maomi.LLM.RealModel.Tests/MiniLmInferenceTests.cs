using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;

namespace Maomi.LLM.RealModel.Tests;

internal static class MiniLmInferenceTests
{
    private static readonly TimeSpan Watchdog = TimeSpan.FromSeconds(30);
    private static void Require(bool value, string message) { if (!value) throw new InvalidDataException(message); }
    private static T Join<T>(Task<T> task) => task.WaitAsync(Watchdog).GetAwaiter().GetResult();
    private static void Join(ValueTask task) => task.AsTask().WaitAsync(Watchdog).GetAwaiter().GetResult();
    private static void Wait(ManualResetEventSlim gate) { if (!gate.Wait(Watchdog)) throw new TimeoutException("MiniLM test gate."); }
    private static void Code(Action action, EngineError code)
    {
        try { action(); } catch (EngineException e) when (e.Code == code) { return; }
        throw new InvalidDataException($"Expected {code}.");
    }
    private sealed class Checkpoint(Action action) : IEmbeddingCheckpoint
    { public void Visit(EmbeddingCheckpoint point) { if (point == EmbeddingCheckpoint.BeforePublish) action(); } }

    internal static void Run(RealAssetContext assets, string path)
    {
        ModelLoader loader = new(new() { MaxControlledBytes = 512L * 1024 * 1024, MaxSessions = 2, MaxCpuConcurrency = 2 },
            adapters: new(MiniLmEmbeddingRuntime.Adapter));
        using var model = loader.Load(path);
        var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxSessions = 4, MaxQueuedTasks = 2, MaxTerminalRecords = 8 });
        EmbeddingResult? retained = null;
        try
        {
            using var firstGate = new ManualResetEventSlim(); using var secondGate = new ManualResetEventSlim();
            using var firstRelease = new ManualResetEventSlim(); using var secondRelease = new ManualResetEventSlim();
            bool blockFirst = true, blockSecond = true, fail = false;
            var firstProgram = new MiniLmEmbeddingProgram(model, null, null, new Checkpoint(() =>
            { if (blockFirst) { firstGate.Set(); Wait(firstRelease); } if (fail) throw new InvalidDataException("injected model computation failure"); }));
            var secondProgram = new MiniLmEmbeddingProgram(model, null, null, new Checkpoint(() =>
            { if (blockSecond) { secondGate.Set(); Wait(secondRelease); } }));
            var first = runtime.CreateSession(model, MiniLmEmbeddingRuntime.Adapter, firstProgram, new() { ConversationId = "first" });
            var second = runtime.CreateSession(model, MiniLmEmbeddingRuntime.Adapter, secondProgram);
            long idle = loader.Budget.ReservedBytes;
            Require(loader.Budget.ActiveSessions == 2 && idle - model.ControlledBytes < 65536, "Idle sessions reserved legacy workspaces or duplicate slots.");
            Code(() => runtime.CreateMiniLmEmbeddingSession(model), EngineError.BudgetExceeded);
            Require(loader.Budget.ReservedBytes == idle && loader.Budget.ActiveSessions == 2, "Session refusal did not roll back.");
            var a = first.Submit("hello world", new() { ExpectedRevision = 0, RequestId = "request-a", Streaming = true });
            var b = second.Submit("hello world");
            try
            {
                Wait(firstGate); Wait(secondGate);
                Require(loader.CpuScheduler.ActiveCompute == 2 && loader.Budget.ActiveSessions == 2, "Two sessions did not overlap on precisely two permits/slots.");
                Code(() => first.Submit("busy"), EngineError.SessionBusy);
                Require(a.TaskId != b.TaskId && a.Snapshot.SessionId != b.Snapshot.SessionId && a.Snapshot.SequenceId != b.Snapshot.SequenceId &&
                    a.Snapshot.ModelInstanceId == model.InstanceId && a.Snapshot.RequestId == "request-a", "Identity mismatch.");
                a.Cancel();
                Require(a.Snapshot.CancellationRequested && !a.Completion.IsCompleted, "Cancellation completed before synchronous work joined.");
                blockSecond = false; secondRelease.Set();
                var completed = Join(b.Completion);
                Require(completed.Status == InferenceTaskStatus.Completed && completed.Output is not null, "Independent second session did not complete.");
                retained = completed.Output;
                Require(first.Snapshot.Revision == 0 && second.Snapshot.Revision == 1, "Session revisions crossed.");
            }
            finally { blockFirst = false; firstRelease.Set(); blockSecond = false; secondRelease.Set(); }
            var stopped = Join(a.Completion);
            Require(stopped.Status == InferenceTaskStatus.Cancelled && stopped.Output is null && first.Snapshot.Revision == 0, "Cancelled task published or committed.");
            Require(runtime.ActiveTaskCount == 0 && runtime.RetainedInputBytes == 0, "Task state/input retained after completion.");
            var terminal = Join(ReadTerminal(a));
            Require(terminal.Count == 1 && terminal[0].IsTerminal && terminal[0].TaskId == a.TaskId && terminal[0].Status == InferenceTaskStatus.Cancelled,
                "Single-step streaming terminal is incorrect.");
            fail = true;
            var failed = Join(first.Submit("hello").Completion);
            Require(failed.Status == InferenceTaskStatus.Failed && failed.Error?.Reason == InferenceFailureReason.ProgramError && failed.Output is null && first.Snapshot.Revision == 0,
                "Program exception did not roll back.");
            fail = false;
            var recovered = Join(first.Submit("hello world").Completion);
            Require(recovered.Status == InferenceTaskStatus.Completed && recovered.Output!.Vector.SequenceEqual(retained!.Vector), "Failure/cancellation recovery changed numeric result.");
            Code(() => first.Submit("stale", new() { ExpectedRevision = 0 }), EngineError.StaleSessionRevision);
            var sequence = first.SequenceId; first.ResetSession();
            Require(first.SequenceId != sequence && first.Snapshot.CachedTokenCount == 0 && !first.Snapshot.NeedsContext, "Stateless reset introduced cache state.");

            // Running timeout cannot publish output or release its resources while the computation is gated.
            firstGate.Reset(); firstRelease.Reset(); blockFirst = true;
            var timeout = first.Submit("hello", new() { Timeout = TimeSpan.FromSeconds(1) });
            try
            {
                Wait(firstGate);
                Require(SpinWait.SpinUntil(() => timeout.Snapshot.CancellationRequested, Watchdog), "Deadline did not cancel running work.");
                Require(!timeout.Completion.IsCompleted, "Deadline released an executing operation.");
            }
            finally { blockFirst = false; firstRelease.Set(); }
            Require(Join(timeout.Completion).Status == InferenceTaskStatus.TimedOut, "Timeout status lost.");

            // Model owner closure preserves existing leases; session close cancels and joins running work.
            firstGate.Reset(); firstRelease.Reset(); blockFirst = true;
            var closing = first.Submit("hello"); Wait(firstGate);
            ValueTask close = first.DisposeAsync();
            try
            {
                Require(closing.Snapshot.CancellationRequested && !close.IsCompleted, "Session close did not cancel and wait.");
                Code(() => first.Submit("closed"), EngineError.Disposed);
                model.Dispose();
                Require(loader.Budget.ReservedBytes > 0 && loader.Budget.ActiveSessions == 2, "Model reclaimed executing weights.");
                Code(() => runtime.CreateMiniLmEmbeddingSession(model), EngineError.ModelClosing);
                Require(Join(second.Submit("hello").Completion).Status == InferenceTaskStatus.Completed, "Existing lease failed after model owner close.");
            }
            finally { blockFirst = false; firstRelease.Set(); }
            Require(Join(closing.Completion).Status == InferenceTaskStatus.Cancelled, "Closing published output.");
            Join(close); Join(second.DisposeAsync());
            Require(runtime.SessionCount == 0 && loader.Budget.ActiveSessions == 0, "Sessions did not release.");
        }
        finally { Join(runtime.DisposeAsync()); model.Dispose(); }
        Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0 && loader.CpuScheduler.QueuedOperations == 0,
            "Production inference resources did not reach zero.");
        Require(retained is { Vector.Count: 384 } && retained.Vector.All(float.IsFinite), "Owned snapshot expired after complete disposal.");
        loader.CpuScheduler.Execute(_ => { }); loader.CpuScheduler.Dispose();
        assets.Output.WriteLine($"PASS production MiniLM {Path.GetFileName(path)} overlap=2 Busy/TaskId/cancel/timeout/error/recovery/stream/reset/closing snapshots=owned final_resources=0");
    }

    private static async Task<List<InferenceEvent>> ReadTerminal(InferenceTask<EmbeddingResult> task)
    { List<InferenceEvent> result = []; await foreach (var item in task.Events) result.Add(item); return result; }
}
