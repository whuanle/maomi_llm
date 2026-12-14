using System.Collections.Concurrent;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Decision;

internal static partial class Program
{
    private static async Task<InferenceResult<T>> Complete<T>(InferenceTask<T> task) => await task.Completion.WaitAsync(TimeSpan.FromMinutes(5));
    private static void Refused(Action action, EngineError code)
    { try { action(); throw new InvalidDataException("Expected refusal: " + code); } catch (EngineException e) when (e.Code == code) { _checks++; } }
    private static async Task NativeResources()
    {
        foreach (string name in new[] { "verdict-small", "watt-flash-0.1" })
        {
            var loader = new ModelLoader(new EngineOptions { MaxControlledBytes = 2L * 1024 * 1024 * 1024, MaxSessions = 4, MaxCpuConcurrency = 2 }, adapters: new ModelAdapterRegistry(Adapter(name)));
            using var cpu = loader.CpuScheduler;
            using (var model = loader.Load(ModelPath(name)))
            {
                using var fixture = JsonDocument.Parse(File.ReadAllBytes($"{Evidence}/{name}-reference.json"));
                var rows = fixture.RootElement.GetProperty("cases").EnumerateArray().Take(2).ToArray();
                await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxSessions = 4, MaxQueuedTasks = 4 });
                await using var a = runtime.CreateSession(model, Adapter(name), NativeProgram(name, model));
                await using var b = runtime.CreateSession(model, Adapter(name), NativeProgram(name, model));
                Check(loader.Budget.ActiveSessions == 2 && loader.Budget.ReservedBytes - model.ControlledBytes < 2 * 1024 * 1024, "Lightweight sessions, no duplicate legacy arenas");
                var x = a.Submit(DecisionWork.Run(ParseRequest(rows[0].GetProperty("request"), true)), new() { RequestId = "A" });
                var y = b.Submit(DecisionWork.Run(ParseRequest(rows[1].GetProperty("request"), true)), new() { RequestId = "B" });
                Check(x.TaskId != y.TaskId && x.Snapshot.SessionId == a.SessionId && y.Snapshot.SessionId == b.SessionId, "Native task/result ownership");
                var rx = await Complete(x); var ry = await Complete(y);
                Check(rx.Status == InferenceTaskStatus.Completed && ry.Status == InferenceTaskStatus.Completed, "Concurrent native results");
                Check(Math.Abs(rx.Output!.Result!.Answers[0].Probabilities[0] - rows[0].GetProperty("answers")[0].GetProperty("probabilities")[0].GetDouble()) <= .002 &&
                    Math.Abs(ry.Output!.Result!.Answers[0].Probabilities[0] - rows[1].GetProperty("answers")[0].GetProperty("probabilities")[0].GetDouble()) <= .002, "Concurrent independent oracle attribution");
                Check(a.Snapshot.CachedTokenCount == 0 && b.Snapshot.CachedTokenCount == 0 && cpu.HighWaterCompute == 2, "Real CPU concurrency without persistent KV");
                double retained = rx.Output.Result.Answers[0].Probabilities[0]; var diagnostic = rx.Output.Result.Diagnostics!.First().Value.ToArray();
                var tokenized = await Complete(a.Submit(DecisionWork.Tokenize("Hello.")));
                Check(tokenized.Status == InferenceTaskStatus.Completed && rx.Output.Result.Answers[0].Probabilities[0] == retained && rx.Output.Result.Diagnostics!.First().Value.SequenceEqual(diagnostic), "Owned snapshots survive scratch reuse");

                var failure = await Complete(a.Submit(DecisionWork.Tokenize(new string('中', 2000))));
                Check(failure.Status == InferenceTaskStatus.Failed && failure.Error?.Code == EngineError.InputLimitExceeded && !a.Snapshot.Busy, "Program error releases writer");
                var recovered = await Complete(a.Submit(DecisionWork.Tokenize("Hello."))); Check(recovered.Status == InferenceTaskStatus.Completed, "Worker survives program error");
                var timed = a.Submit(DecisionWork.Run(ParseRequest(rows[0].GetProperty("request"), false)), new() { Timeout = TimeSpan.FromMilliseconds(1) });
                Check((await Complete(timed)).Status == InferenceTaskStatus.TimedOut && !a.Snapshot.Busy, "Native timeout and writer recovery");
                using (var cancelled = new CancellationTokenSource())
                {
                    cancelled.Cancel(); var stopped = a.Submit(DecisionWork.Run(ParseRequest(rows[0].GetProperty("request"), false)), cancellationToken: cancelled.Token);
                    Check((await Complete(stopped)).Status == InferenceTaskStatus.Cancelled, "Pre-cancelled native task");
                }
                using (var entered = new ManualResetEventSlim())
                {
                    var observer = new ObservedNativeProgram(NativeProgram(name, model), step => { if (step == 2) entered.Set(); });
                    await using var numerical = runtime.CreateSession(model, Adapter(name), observer);
                    var partial = numerical.Submit(DecisionWork.Run(DecisionRequest.Noul(string.Concat(Enumerable.Repeat("hello ", 200)), "Does the text greet someone?")));
                    Check(entered.Wait(TimeSpan.FromSeconds(30)), "Reached real numerical step after preprocessing");
                    await Task.Delay(30);
                    Check(!partial.Completion.IsCompleted && cpu.ActiveCompute > 0, "Native forward actually active before cancellation");
                    partial.Cancel(); var stopped = await Complete(partial);
                    Check(stopped.Status == InferenceTaskStatus.Cancelled && stopped.Output is null && numerical.Snapshot.Revision == 0 && !numerical.Snapshot.Busy, "Mid-forward cancellation releases writer without result/commit");
                }
                using (var facade = new DecisionSession(model, Adapter(name), NativeProgram(name, model), runtime))
                {
                    bool prevented = false;
                    cpu.Execute(_ => { try { facade.Noul("Hello.", "Greeting?"); } catch (InvalidOperationException) { prevented = true; } });
                    Check(prevented && !facade.Session.Snapshot.Busy, "Sync facade rejects shared-permit blocking waits");
                    using (loader.Budget.Reserve(loader.Budget.CapacityBytes - loader.Budget.ReservedBytes - 1024))
                    { Refused(() => facade.Submit(DecisionWork.Tokenize("Hello.")), EngineError.BudgetExceeded); Check(!facade.Session.Snapshot.Busy, "Budget rejection leaves no writer"); }
                    Check(facade.Tokenize("Hello.").Length > 0, "Sync facade recovers after budget refusal");
                }
                // Model owner closure preserves existing leases. A new admission is refused.
                model.Dispose();
                Refused(() => runtime.CreateSession(model, Adapter(name), NativeProgram(name, model)), EngineError.ModelClosing);
                Check((await Complete(a.Submit(DecisionWork.Tokenize("Hello.")))).Status == InferenceTaskStatus.Completed, "Existing native lease survives owner close");
                var closing = a.Submit(DecisionWork.Run(ParseRequest(rows[0].GetProperty("request"), false)));
                await a.DisposeAsync(); Check((await Complete(closing)).Status == InferenceTaskStatus.Cancelled, "Session close cancels/drains native task");
                Refused(() => a.Submit(DecisionWork.Tokenize("closed")), EngineError.Disposed);
                Check(runtime.RetainedInputBytes == 0 && runtime.ActiveTaskCount == 0, "Native input and task resources released");
            }
            Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && cpu.ActiveCompute == 0 && cpu.QueuedOperations == 0, "Native shutdown four counters zero");
            await QueueResources(name);
            Console.WriteLine("RESOURCES " + name + " PASS");
        }
        await CrossModelResources();
    }
    private static async Task QueueResources(string name)
    {
        var loader = new ModelLoader(new EngineOptions { MaxControlledBytes = 2L * 1024 * 1024 * 1024, MaxSessions = 4 }, adapters: new ModelAdapterRegistry(Adapter(name)));
        using var cpu = loader.CpuScheduler;
        using (var model = loader.Load(ModelPath(name)))
        {
            await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 4, MaxSessions = 4 });
            using var blocker = new QueueBarrier();
            await using var blockSession = runtime.CreateSession(model, Adapter(name), blocker);
            await using var session = runtime.CreateSession(model, Adapter(name), NativeProgram(name, model));
            var held = blockSession.Submit(0); Check(blocker.Entered.Wait(TimeSpan.FromSeconds(30)), "Queue barrier entered");
            var request = DecisionWork.Run(DecisionRequest.Noul("Hello.", "Greeting?"));
            var queued = session.Submit(request); Check(queued.Snapshot.Status == InferenceTaskStatus.Queued && runtime.RetainedInputBytes >= request.InputBytes, "Queued snapshot quota");
            Refused(() => session.Submit(request), EngineError.SessionBusy);
            queued.Cancel(); Check((await Complete(queued)).Status == InferenceTaskStatus.Cancelled && !session.Snapshot.Busy, "Queued cancellation recovers");
            var deadline = session.Submit(request, new() { Timeout = TimeSpan.FromMilliseconds(10) });
            Check((await Complete(deadline)).Status == InferenceTaskStatus.TimedOut, "Queue timeout recovers");
            var replacement = session.Submit(DecisionWork.Tokenize("Hello.")); blocker.Release.Set(); await Complete(held);
            Check((await Complete(replacement)).Status == InferenceTaskStatus.Completed, "FIFO worker resumes after queued cancel/deadline");
            var closing = session.Submit(request); await runtime.DisposeAsync(); Check((await Complete(closing)).Status == InferenceTaskStatus.Cancelled, "Runtime close drains native task");
        }
        Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && cpu.ActiveCompute == 0 && cpu.QueuedOperations == 0, "Queue runtime shutdown zero");
    }
    private static async Task CrossModelResources()
    {
        var loader = new ModelLoader(new EngineOptions { MaxControlledBytes = 4L * 1024 * 1024 * 1024, MaxSessions = 4, MaxCpuConcurrency = 2 }, adapters: new ModelAdapterRegistry(Adapter("verdict-small"), Adapter("watt-flash-0.1")));
        using var cpu = loader.CpuScheduler;
        using (var verdict = loader.Load(ModelPath("verdict-small")))
        using (var watt = loader.Load(ModelPath("watt-flash-0.1")))
        {
            await using var runtime = verdict.CreateInferenceRuntime(new() { WorkerCount = 2, MaxQueuedTasks = 4, MaxSessions = 4 });
            await using var a = runtime.CreateSession(verdict, Adapter("verdict-small"), NativeProgram("verdict-small", verdict));
            await using var b = runtime.CreateSession(watt, Adapter("watt-flash-0.1"), NativeProgram("watt-flash-0.1", watt));
            using var fa = JsonDocument.Parse(File.ReadAllBytes(Evidence + "/verdict-small-reference.json"));
            using var fb = JsonDocument.Parse(File.ReadAllBytes(Evidence + "/watt-flash-0.1-reference.json"));
            var x = a.Submit(DecisionWork.Run(ParseRequest(fa.RootElement.GetProperty("cases")[0].GetProperty("request"), false)));
            var y = b.Submit(DecisionWork.Run(ParseRequest(fb.RootElement.GetProperty("cases")[0].GetProperty("request"), false)));
            Check(x.Snapshot.ModelInstanceId != y.Snapshot.ModelInstanceId && x.TaskId != y.TaskId, "Cross-architecture model/task identities");
            var rx = await Complete(x); var ry = await Complete(y);
            Check(rx.Status == InferenceTaskStatus.Completed && ry.Status == InferenceTaskStatus.Completed, "Both architectures execute through one frozen Core runtime");
            Check(Math.Abs(rx.Output!.Result!.Answers[0].Probabilities[0] - fa.RootElement.GetProperty("cases")[0].GetProperty("answers")[0].GetProperty("probabilities")[0].GetDouble()) <= .002 &&
                Math.Abs(ry.Output!.Result!.Answers[0].Probabilities[0] - fb.RootElement.GetProperty("cases")[0].GetProperty("answers")[0].GetProperty("probabilities")[0].GetDouble()) <= .002, "Cross-model result ownership and independent numeric parity");
        }
        Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && cpu.ActiveCompute == 0 && cpu.QueuedOperations == 0, "Cross-model shared-budget final zero");
        Console.WriteLine("RESOURCES cross-model shared Core/budget PASS");
    }
    private sealed class ObservedNativeProgram(InferenceProgram<DecisionWork, DecisionOutput> inner, Action<int> onStep) : InferenceProgram<DecisionWork, DecisionOutput>
    {
        public override int WorkspaceBytes => inner.WorkspaceBytes;
        public override long OperationStateBytes => inner.OperationStateBytes;
        public override int GetWorkspaceBytes(DecisionWork input) => inner.GetWorkspaceBytes(input);
        public override long GetOperationStateBytes(DecisionWork input) => inner.GetOperationStateBytes(input);
        public override long GetInputBytes(DecisionWork input) => inner.GetInputBytes(input);
        public override InferenceOperation<DecisionOutput> CreateOperation(DecisionWork input) => new Op(inner.CreateOperation(input), onStep);
        private sealed class Op(InferenceOperation<DecisionOutput> inner, Action<int> onStep) : InferenceOperation<DecisionOutput>
        {
            private int _steps;
            public override InferenceStep<DecisionOutput> ExecuteStep(InferenceContext context, CancellationToken cancellationToken) { onStep(++_steps); return inner.ExecuteStep(context, cancellationToken); }
            public override void Dispose() => inner.Dispose();
        }
    }
    private sealed class QueueBarrier : InferenceProgram<int, int>, IDisposable
    {
        internal readonly ManualResetEventSlim Entered = new(), Release = new();
        public override int WorkspaceBytes => 0;
        public override long OperationStateBytes => 256;
        public override long GetInputBytes(int input) => 4;
        public override InferenceOperation<int> CreateOperation(int input) => new Op(this);
        public void Dispose() { Entered.Dispose(); Release.Dispose(); }
        private sealed class Op(QueueBarrier parent) : InferenceOperation<int>
        {
            public override InferenceStep<int> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
            { parent.Entered.Set(); if (!parent.Release.Wait(TimeSpan.FromSeconds(30), cancellationToken)) throw new TimeoutException("Test queue barrier"); return InferenceStep<int>.Complete(0); }
        }
    }
}
