using System.Collections.Concurrent;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
#if JEVOS_Q4
using Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

namespace Maomi.LLM.JevOS.Q4.Tests;
#else
using Maomi.LLM.Runtime.Models.Jev.JevOS;

namespace Maomi.LLM.JevOS.Tests;
#endif

// External public consumer: no friend access, injected model state, or independent reference rewrites.
internal static class InferenceTests
{
    private static int _checks;
    private static void Check(bool condition, string message)
    { if (!condition) throw new InvalidDataException(message); _checks++; }
    private static async Task<InferenceResult<T>> Finish<T>(InferenceTask<T> task)
        => await task.Completion.WaitAsync(TimeSpan.FromMinutes(5));
    private static void Refused(Action action, EngineError code)
    {
        try { action(); throw new InvalidDataException("Expected refusal: " + code); }
        catch (EngineException error) when (error.Code == code) { _checks++; }
    }
    internal static async Task<int> Run(string path, string referencePath = "artifacts/jevos-reference/reference-full.json", string expectedSha = JevOsRuntime.ModelSha256)
    {
        _checks = 0;
        var loader = new ModelLoader(JevOsRuntime.CreateEngineOptions() with { MaxCpuConcurrency = 2 },
            adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
        using var scheduler = loader.CpuScheduler;
        using (var model = loader.Load(path))
        {
            await ConcurrentHeader(model);
            await ConcurrentResults(loader, model, referencePath, expectedSha);
            await QueueAndLifecycle(loader, model);
            await CompositeYield(loader, model);
            await PrefixParity(model);
            await Limits(loader, model);
            Check(loader.Budget.ActiveSessions == 0 && loader.Budget.ReservedBytes == model.ControlledBytes, "Runtime/model ownership leak");
        }
        Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && scheduler.ActiveCompute == 0 && scheduler.QueuedOperations == 0, "Final four counters must be zero");
        Console.WriteLine($"INFERENCE PASS {_checks} checks; resources zero; DynamicCode={System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported}");
        return _checks;
    }
    private static async Task ConcurrentHeader(LoadedModel model)
    {
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxSessions = 2 });
        await using var left = model.CreateJevOsInferenceSession(runtime);
        await using var right = model.CreateJevOsInferenceSession(runtime);
        string first = JevOsSession.BuildPrompt("The door is closed.", "Is the door open?");
        string second = JevOsSession.BuildPrompt("包裹已于昨天签收。", "快递已经送到了吗？");
        var a = left.Submit(JevOsRequest.RunPrompt(first));
        var b = right.Submit(JevOsRequest.RunPrompt(second));
        var x = (await Finish(a)).Output!.Binary!;
        var y = (await Finish(b)).Output!.Binary!;
        var again = left.Submit(JevOsRequest.RunPrompt(second));
        var other = right.Submit(JevOsRequest.RunPrompt(first));
        Check((await Finish(again)).Output!.Binary == y && (await Finish(other)).Output!.Binary == x,
            "Concurrent header initialization changes results across sessions");
        Check(left.Snapshot.CachedTokenCount == 0 && right.Snapshot.CachedTokenCount == 0,
            "Fixed template must not populate session KV");
    }

    private static async Task ConcurrentResults(ModelLoader loader, LoadedModel model, string referencePath, string expectedSha)
    {
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxQueuedTasks = 4, MaxSessions = 4 });
        long before = loader.Budget.ReservedBytes;
        await using var a = model.CreateJevOsInferenceSession(runtime, new() { ConversationId = "A" });
        await using var b = model.CreateJevOsInferenceSession(runtime, new() { ConversationId = "B" });
        Check(loader.Budget.ActiveSessions == 2 && loader.Budget.ReservedBytes - before < 16384, "Idle sessions must have exactly two slots and no legacy arena");
        using var reference = JsonDocument.Parse(File.ReadAllBytes(referencePath));
        Check(reference.RootElement.GetProperty("modelSha256").GetString() == expectedSha, "Inference reference checkpoint differs");
        var probes = reference.RootElement.GetProperty("cases").EnumerateArray().Take(2).ToArray();
        var first = a.Submit(JevOsRequest.RunPrompt(probes[0].GetProperty("prompt").GetString()!, true), new() { RequestId = "first", Streaming = true });
        var second = b.Submit(JevOsRequest.RunPrompt(probes[1].GetProperty("prompt").GetString()!), new() { RequestId = "second" });
        Check(first.TaskId != second.TaskId && first.Snapshot.SessionId == a.SessionId && second.Snapshot.SessionId == b.SessionId, "Independent task/session identities");
        Check(first.Snapshot.ConversationId == "A" && second.Snapshot.RequestId == "second", "Correlation ownership");
        var x = await Finish(first); var y = await Finish(second);
        Check(x.Status == InferenceTaskStatus.Completed && y.Status == InferenceTaskStatus.Completed, "Concurrent real execution");
        for (int i = 0; i < 2; i++)
        {
            var result = i == 0 ? x.Output!.Binary! : y.Output!.Binary!;
            var row = probes[i]; var logits = row.GetProperty("logits").EnumerateArray().Select(v => v.GetSingle()).ToArray();
            Check(Math.Abs(result.NoLogit - logits[0]) <= .01 && Math.Abs(result.YesLogit - logits[1]) <= .01 &&
                Math.Abs(result.YesProbability - row.GetProperty("yesProbability").GetDouble()) <= .002, "Independent reference and result attribution");
        }
        int terminals = 0;
        await foreach (var item in first.Events)
        {
            Check(item.TaskId == first.TaskId && item.SessionId == a.SessionId, "Event attribution");
            if (item.IsTerminal) terminals++;
        }
        Check(terminals == 1 && a.Snapshot.Revision == 1 && b.Snapshot.Revision == 1 && a.Snapshot.CachedTokenCount == 0, "Committed revisions without KV");
        var retained = x.Output!.Binary!; float trace = retained.Diagnostics!["embedding-first"][0];
        var again = await Finish(a.Submit(JevOsRequest.RunTokens([0])));
        Check(again.Status == InferenceTaskStatus.Completed && retained.Diagnostics["embedding-first"][0] == trace, "Owned diagnostic snapshot survives scratch reuse");
        Check(runtime.RetainedInputBytes == 0 && runtime.ActiveTaskCount == 0, "Completed tasks release inputs");
        Check(schedulerPeak(loader) == 2, "Two sessions actually obtained concurrent CPU permits");
        static int schedulerPeak(ModelLoader source) => source.CpuScheduler.HighWaterCompute;
        Console.WriteLine("INFERENCE concurrent real results/identities/snapshots PASS");
    }
    private static async Task QueueAndLifecycle(ModelLoader loader, LoadedModel model)
    {
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 4, MaxSessions = 4 });
        using var block = new BarrierProgram();
        await using var blocker = runtime.CreateSession(model, JevOsRuntime.Adapter, block);
        await using var session = model.CreateJevOsInferenceSession(runtime);
        var occupying = blocker.Submit(0);
        Check(block.Entered.Wait(TimeSpan.FromSeconds(30)), "Worker reached barrier");
        int[] callerTokens = [0]; var request = JevOsRequest.RunTokens(callerTokens, true); callerTokens[0] = -1;
        var queued = session.Submit(request);
        Check(runtime.RetainedInputBytes >= request.InputBytes && queued.Snapshot.Status == InferenceTaskStatus.Queued, "Bounded token snapshot charged while queued");
        Refused(() => session.Submit(request), EngineError.SessionBusy);
        queued.Cancel(); Check((await Finish(queued)).Status == InferenceTaskStatus.Cancelled && !session.Snapshot.Busy, "Queued cancellation releases writer");
        var timeout = session.Submit(request, new() { Timeout = TimeSpan.FromMilliseconds(20) });
        Check((await Finish(timeout)).Status == InferenceTaskStatus.TimedOut && !session.Snapshot.Busy, "Queue deadline recovery");
        var recovering = session.Submit(request);
        block.Release.Set(); Check((await Finish(occupying)).Status == InferenceTaskStatus.Completed, "Barrier released");
        var recovered = await Finish(recovering);
        Check(recovered.Status == InferenceTaskStatus.Completed && recovered.Output!.Binary!.PromptTokens == 1, "Snapshot unaffected by caller mutation and queue recovery");
        var badPrompt = session.Submit(JevOsRequest.RunPrompt(string.Concat(Enumerable.Repeat("<s>", 513))));
        var error = await Finish(badPrompt);
        Check(error.Status == InferenceTaskStatus.Failed && error.Error?.Code == EngineError.InputLimitExceeded, "Real tokenizer exception is a failed task");
        Check(!session.Snapshot.Busy, "Program exception releases writer");
        var task = session.Submit(JevOsRequest.Run("Hello.", "Is this a greeting?"));
        Check(SpinWait.SpinUntil(() => task.Snapshot.Status == InferenceTaskStatus.Running, TimeSpan.FromSeconds(30)), "Real execution started");
        task.Cancel(); Check((await Finish(task)).Status == InferenceTaskStatus.Cancelled, "Running cancellation");
        var timed = session.Submit(JevOsRequest.Run("Hello.", "Is this a greeting?"), new() { Timeout = TimeSpan.FromMilliseconds(50) });
        Check((await Finish(timed)).Status == InferenceTaskStatus.TimedOut, "Running timeout");
        var retry = await Finish(session.Submit(JevOsRequest.Run("Hello.", "Is this a greeting?")));
        Check(retry.Status == InferenceTaskStatus.Completed && retry.Output!.Binary!.YesProbability > .9, "Worker/writer survives errors, cancel and timeout");
        using (var enteredForward = new ManualResetEventSlim())
        {
            var observed = new ObservedProgram(new(model.Kernels), new(), step => { if (step == 2) enteredForward.Set(); });
            await using var numerical = runtime.CreateSession(model, JevOsRuntime.Adapter, observed);
            var partial = numerical.Submit(JevOsRequest.Run("Hello.", "Is this a greeting?"));
            Check(enteredForward.Wait(TimeSpan.FromSeconds(30)), "Real neural forward reached, after tokenizer step");
            await Task.Delay(50);
            Check(!partial.Completion.IsCompleted && loader.CpuScheduler.ActiveCompute == 1, "Neural computation is active before cancellation");
            partial.Cancel();
            Check((await Finish(partial)).Status == InferenceTaskStatus.Cancelled && numerical.Snapshot.Revision == 0 && !numerical.Snapshot.Busy, "Mid-forward cancellation publishes no result/revision and releases writer");
        }
        var closing = session.Submit(JevOsRequest.Run("Hello.", "Is this a greeting?"));
        await session.DisposeAsync(); Check((await Finish(closing)).Status == InferenceTaskStatus.Cancelled, "Close joins active task");
        Refused(() => session.Submit(request), EngineError.Disposed);
        Check(runtime.ActiveTaskCount == 0 && runtime.RetainedInputBytes == 0 && loader.CpuScheduler.ActiveCompute == 0, "Cancellation/close resources");
        Console.WriteLine("INFERENCE queued/running cancel, deadlines, Busy, worker recovery and close PASS");
    }
    private static async Task CompositeYield(ModelLoader loader, LoadedModel model)
    {
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 4, MaxSessions = 4 });
        var steps = new ConcurrentQueue<string>();
        var program = new ObservedProgram(new(model.Kernels), steps);
        await using var a = runtime.CreateSession(model, JevOsRuntime.Adapter, program);
        await using var b = runtime.CreateSession(model, JevOsRuntime.Adapter, program);
        // Hold the sole worker until both real composite tasks are enqueued, ensuring deterministic FIFO yields.
        using var barrier = new BarrierProgram();
        await using var gate = runtime.CreateSession(model, JevOsRuntime.Adapter, barrier);
        var held = gate.Submit(0); Check(barrier.Entered.Wait(TimeSpan.FromSeconds(30)), "Composite queue barrier");
        string[] choices = ["greeting", "farewell"];
        var choice = a.Submit(JevOsRequest.Choose("Hello.", "Classify the text.", choices));
        choices[0] = "MUTATED";
        var score = b.Submit(JevOsRequest.Score("Excellent.", "Rate sentiment.", ["negative", "positive"]));
        barrier.Release.Set(); await Finish(held);
        var x = await Finish(choice); var y = await Finish(score);
        Check(x.Status == InferenceTaskStatus.Completed && y.Status == InferenceTaskStatus.Completed && x.Output!.Choice is not null && y.Output!.Score is not null, "Real Choose/Score combined in one worker without nested waiting");
        string[] order = steps.ToArray();
        Check(order.Length == 5 && order[0] == choice.TaskId.ToString() && order[1] == score.TaskId.ToString() &&
            order[2] == choice.TaskId.ToString() && order[3] == score.TaskId.ToString() && order[4] == choice.TaskId.ToString(), "Composite steps yield FIFO between binary candidates");
        Check(x.Output!.Choice!.Probabilities.Count == 2 && Math.Abs(x.Output.Choice.Probabilities.Sum() - 1) < 1e-12 && y.Output!.Score!.Probabilities.Count == 2, "Real composite result assembly");
        Check(loader.Budget.ActiveSessions == 3 && a.Snapshot.Revision == 1 && b.Snapshot.Revision == 1, "No child sessions or child task commits");
        Console.WriteLine("INFERENCE real Choose/Score single-operation FIFO yields PASS");
    }
    private static async Task PrefixParity(LoadedModel model)
    {
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxSessions = 3 });
        await using var binary = model.CreateJevOsSession(runtime);
        await using var decisions = model.CreateJevOsSession(runtime);
        const string evidence = "Delivery is late.", instruction = "Classify.";
        string[] choices = ["billing", "shipping or delayed delivery", "其他"];
        string body = instruction + "\nCandidates:" + string.Concat(choices.Select(x => "\n- " + x));
        var expectedChoice = JevOsChoiceResult.FromBinaryProbabilities(choices.Select(x =>
            binary.Run(evidence, body + "\nAmong the candidates, is it this one?\nCandidate: " + x).YesProbability).ToArray());
        string[] levels = ["bad", "neutral", "very good"];
        string scale = instruction + "\nScale from lowest to highest: " + string.Join(" < ", levels);
        var expectedScore = JevOsScoreResult.FromThresholdProbabilities(levels.Skip(1).Select(x =>
            binary.Run(evidence, scale + "\nIs the answer at the following level or higher?\nLevel: " + x).YesProbability).ToArray());
        var choice = decisions.Submit(JevOsRequest.Choose(evidence, instruction, choices));
        var score = binary.Submit(JevOsRequest.Score(evidence, instruction, levels));
        var actualChoice = (await Finish(choice)).Output!.Choice!;
        var actualScore = (await Finish(score)).Output!.Score!;
        Check(actualChoice.Probabilities.SequenceEqual(expectedChoice.Probabilities) &&
              actualChoice.BestIndex == expectedChoice.BestIndex, "Concurrent choice matches independent binary forwards");
        Check(actualScore.Probabilities.SequenceEqual(expectedScore.Probabilities) &&
              actualScore.Score == expectedScore.Score, "Concurrent score matches independent binary forwards");
        var tie = decisions.Choose("Hello.", instruction, ["same", "same "]);
        Check(tie.Probabilities.SequenceEqual(new[] { .5, .5 }) && tie.BestIndex == 0, "Identical token sequences still retain a final query");

        // Cancel after candidate zero has populated all layers, before reading candidate one's prefix.
        using var stop = new CancellationTokenSource();
        var observed = new ObservedProgram(new(model.Kernels), new(), step => { if (step == 3) stop.Cancel(); });
        await using var session = runtime.CreateSession(model, JevOsRuntime.Adapter, observed);
        var cancelled = session.Submit(JevOsRequest.Choose(evidence, instruction, choices), cancellationToken: stop.Token);
        Check((await Finish(cancelled)).Status == InferenceTaskStatus.Cancelled &&
              session.Snapshot.Revision == 0 && !session.Snapshot.Busy, "Cancellation after prefix capture releases writer");
        var retry = await Finish(session.Submit(JevOsRequest.Choose(evidence, instruction, choices)));
        Check(retry.Output!.Choice!.Probabilities.SequenceEqual(expectedChoice.Probabilities) &&
              session.Snapshot.Revision == 1, "Fresh prefix after cancellation");
        Console.WriteLine("INFERENCE concurrent prefix parity, identical tokens, cancellation and reuse PASS");
    }
    private static async Task Limits(ModelLoader loader, LoadedModel model)
    {
        await using (var runtime = model.CreateInferenceRuntime(new() { MaxRetainedInputBytes = 1 }))
        {
            await using var session = model.CreateJevOsInferenceSession(runtime);
            Refused(() => session.Submit(JevOsRequest.RunTokens([0])), EngineError.BudgetExceeded);
            Check(!session.Snapshot.Busy && runtime.ActiveTaskCount == 0, "Input quota refusal leaves no writer");
            try
            {
                model.CreateJevOsInferenceSession(runtime, new() { KvCacheLayout = new(1, 1, 1, 1, Maomi.LLM.Runtime.State.KvCacheElementType.Float32) });
                throw new InvalidDataException("Persistent KV accepted");
            }
            catch (ArgumentException) { _checks++; }
        }
        await using (var runtime = model.CreateInferenceRuntime(new() { MaxWorkspaceBytes = 1 }))
        {
            await using var session = model.CreateJevOsInferenceSession(runtime);
            Refused(() => session.Submit(JevOsRequest.RunTokens([0])), EngineError.BudgetExceeded);
            Check((await Finish(session.Submit(JevOsRequest.TokenizePrompt("<s>")))).Status == InferenceTaskStatus.Completed,
                "Low-workspace tokenizer succeeds after forward rejection");
        }
        await using (var runtime = model.CreateInferenceRuntime(new()))
        {
            await using var session = model.CreateJevOsInferenceSession(runtime);
            using (loader.Budget.Reserve(loader.Budget.CapacityBytes - loader.Budget.ReservedBytes - 20 * 1024 * 1024))
            {
                Refused(() => session.Submit(JevOsRequest.RunTokens(new int[512])), EngineError.BudgetExceeded);
                Check(!session.Snapshot.Busy, "Scratch admission failure never claims writer");
                var shortInput = await Finish(session.Submit(JevOsRequest.RunTokens([0])));
                Check(shortInput.Status == InferenceTaskStatus.Completed && shortInput.Output!.Binary!.PromptTokens == 1,
                    "Single-token workspace fits after rejecting a full prefix under the same budget");
            }
            var success = await Finish(session.Submit(JevOsRequest.TokenizePrompt("<s>")));
            Check(success.Status == InferenceTaskStatus.Completed && success.Output!.Tokens!.SequenceEqual(new[] { 0 }), "Budget failure worker recovers");
            using (var facade = model.CreateJevOsSession(runtime))
            {
                bool rejected = false;
                loader.CpuScheduler.Execute(_ =>
                {
                    try { facade.RunTokens([0]); }
                    catch (InvalidOperationException) { rejected = true; }
                });
                Check(rejected && !facade.InferenceSession.Snapshot.Busy, "Sync facade refuses a blocking wait under shared CPU permit before submission");
            }
            var running = session.Submit(JevOsRequest.RunTokens([0]));
            await runtime.DisposeAsync(); Check((await Finish(running)).Status == InferenceTaskStatus.Cancelled, "Runtime close cancels and drains");
        }
        bool used = false; loader.CpuScheduler.Execute(_ => used = true);
        Check(used, "Shared CPU scheduler still owned by caller");
    }
    private sealed class BarrierProgram : InferenceProgram<int, int>, IDisposable
    {
        internal readonly ManualResetEventSlim Entered = new(), Release = new();
        public override int WorkspaceBytes => 0;
        public override long OperationStateBytes => 256;
        public override long GetInputBytes(int input) => 4;
        public override InferenceOperation<int> CreateOperation(int input) => new BarrierOperation(this);
        public void Dispose() { Entered.Dispose(); Release.Dispose(); }
        private sealed class BarrierOperation(BarrierProgram owner) : InferenceOperation<int>
        {
            public override InferenceStep<int> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
            { owner.Entered.Set(); if (!owner.Release.Wait(TimeSpan.FromSeconds(30), cancellationToken)) throw new TimeoutException("Test barrier"); return InferenceStep<int>.Complete(1); }
        }
    }
    private sealed class ObservedProgram(JevOsInferenceProgram inner, ConcurrentQueue<string> steps, Action<int>? onStep = null) : InferenceProgram<JevOsRequest, JevOsOutput>
    {
        public override int WorkspaceBytes => inner.WorkspaceBytes;
        public override long OperationStateBytes => inner.OperationStateBytes;
        public override int GetWorkspaceBytes(JevOsRequest input) => inner.GetWorkspaceBytes(input);
        public override long GetOperationStateBytes(JevOsRequest input) => inner.GetOperationStateBytes(input);
        public override long GetInputBytes(JevOsRequest input) => inner.GetInputBytes(input);
        public override InferenceOperation<JevOsOutput> CreateOperation(JevOsRequest input) => new ObservedOperation(inner.CreateOperation(input), steps, onStep);
        private sealed class ObservedOperation(InferenceOperation<JevOsOutput> operation, ConcurrentQueue<string> steps, Action<int>? onStep) : InferenceOperation<JevOsOutput>
        {
            private int _step;
            public override InferenceStep<JevOsOutput> ExecuteStep(InferenceContext context, CancellationToken cancellationToken)
            { steps.Enqueue(context.TaskId.ToString()); onStep?.Invoke(++_step); return operation.ExecuteStep(context, cancellationToken); }
            public override void Dispose() => operation.Dispose();
        }
    }
}
