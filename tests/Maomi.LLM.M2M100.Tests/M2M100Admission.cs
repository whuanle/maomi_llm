using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

static partial class Suite
{
    private static async Task Admission(ModelLoader loader, LoadedModel model, InferenceRuntimeOptions options)
    {
        var budget = loader.Budget;
        foreach (var denied in new[] { options with { MaxWorkspaceBytes = options.MaxWorkspaceBytes - 1 },
                                      options with { MaxOperationStateBytes = options.MaxOperationStateBytes - 1 } })
        {
            long before = budget.ReservedBytes;
            await using (var runtime = model.CreateInferenceRuntime(denied))
            await using (var session = runtime.CreateM2M100TranslationSession(model))
            {
                long open = budget.ReservedBytes;
                var start = session.Snapshot;
                Check.ThrowsEngine(EngineError.BudgetExceeded, () => session.Submit(Hello), "below declared limit");
                Check.Equal(true, start.SequenceId != session.Snapshot.SequenceId, "denial after reset");
                Check.Equal(start.Revision + 1, session.Snapshot.Revision, "denied revision");
                Check.Equal(0, runtime.ActiveTaskCount, "no failed admission retained");
                Check.Equal(0L, runtime.RetainedInputBytes, "no rejected input retained");
                Check.Equal(open, budget.ReservedBytes, "admission allowance rolled back");
            }
            Check.Equal(before, budget.ReservedBytes, "closed resource-limited runtime");
        }
        var observer = new Observer();
        int starts = 0;
        observer.At = (point, _) => { if (point == M2M100Checkpoint.BeforeEncoder) Interlocked.Increment(ref starts); };
        var clock = new TestClock();
        await using var host = model.CreateInferenceRuntime(options, clock);
        long preSessions = budget.ReservedBytes;
        var program = new M2M100TranslationProgram(model, new() { MaxNewTokens = 1 }, observer);
        await using var first = new M2M100TranslationInferenceSession(host, model, program, "a");
        await using var queued = new M2M100TranslationInferenceSession(host, model, program, "b");
        await using var overflow = new M2M100TranslationInferenceSession(host, model, program, "c");
        long light = budget.ReservedBytes - preSessions;
        Check.Equal(true, light < 1L << 20, "three idle session metadata reservations below one MiB");
        using var held = new ManualResetEventSlim();
        var entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var blocker = Task.Run(() => model.CpuScheduler.Execute(_ =>
        {
            entered.SetResult();
            if (!held.Wait(Deadline)) throw new TimeoutException("held CPU permit");
        }));
        try
        {
            await entered.Task.WaitAsync(Deadline);
            long physical = GC.GetTotalAllocatedBytes(true), admission = budget.ReservedBytes;
            var a = first.Submit(Hello);
            var b = queued.Submit(Hello);
            await Until(() => model.CpuScheduler.QueuedOperations == 1);
            long queuedAllocation = GC.GetTotalAllocatedBytes(true) - physical;
            long reserved = budget.ReservedBytes - admission;
            Check.Equal(true, queuedAllocation < program.WorkspaceBytes, "queued before CPU admission allocated a full workspace");
            Check.Equal(true, reserved >= 2L * (program.WorkspaceBytes + program.OperationStateBytes), "logical state/workspace reservations for both jobs");
            Check.Equal(0, Volatile.Read(ref starts), "neither encoder started before CPU admission");
            Console.WriteLine($"PASS three idle sessions controlled_bytes={light}; two admitted blocked jobs managed_allocated={queuedAllocation} logical_reserved={reserved} before execution");
            Busy(first); Busy(queued);
            var before = overflow.Snapshot;
            Check.ThrowsEngine(EngineError.BudgetExceeded, () => overflow.Submit(Hello, new() { ExpectedRevision = before.Revision }), "queue full");
            var fresh = overflow.Snapshot;
            Check.Equal(before.Revision + 1, fresh.Revision, "queue refusal consumed reset");
            Check.Equal(true, before.SequenceId != fresh.SequenceId, "queue refusal sequence changed");
            Check.ThrowsEngine(EngineError.StaleSessionRevision, () => overflow.Submit(Hello, new() { ExpectedRevision = before.Revision }), "stale before reset");
            Check.Equal(fresh, overflow.Snapshot, "stale check no reset");
            Check.Equal(InferenceTaskStatus.Queued, b.Snapshot.Status, "second task queued");
            Check.Equal(true, b.Cancel(), "queued cancel accepted");
            await Failure(b, queued, InferenceTaskStatus.Cancelled, InferenceFailureReason.Cancelled);
            var timed = queued.Submit(Hello, new() { Timeout = TimeSpan.FromDays(1) });
            clock.Fire();
            await Failure(timed, queued, InferenceTaskStatus.TimedOut, InferenceFailureReason.Timeout);
            var retry = overflow.Submit(Hello, new() { ExpectedRevision = fresh.Revision });
            held.Set();
            await blocker;
            Check.Sequence(new[] { 2, 2 }, (await Success(a)).TokenIds, "first after CPU release");
            Check.Sequence(new[] { 2, 2 }, (await Success(retry)).TokenIds, "refreshed retry");
            Check.Sequence(new[] { 2, 2 }, (await Success(queued.Submit(Hello))).TokenIds, "queued cancellation/timeout retry");
        }
        finally { held.Set(); await blocker; }
        Console.WriteLine("PASS below workspace/state limits, queue overfill, stale/retry, queued cancellation and timeout");
    }

    private static async Task Until(Func<bool> condition)
    {
        using var deadline = new CancellationTokenSource(Deadline);
        while (!condition()) await Task.Delay(5, deadline.Token);
    }

    private static async Task RealInputLimits(LoadedModel model, InferenceRuntimeOptions options)
    {
        Check.Throws<ArgumentOutOfRangeException>(() => model.CreateM2M100TranslationSession(new() { MaxNewTokens = 0 }), "max=0");
        Check.Throws<ArgumentOutOfRangeException>(() => model.CreateM2M100TranslationSession(new() { MaxNewTokens = 161 }), "max=161");
        await using var runtime = model.CreateInferenceRuntime(options);
        await using var session = runtime.CreateM2M100TranslationSession(model, new() { MaxNewTokens = 1 });
        string full = string.Join(' ', Enumerable.Repeat("a", 510));
        foreach (var (request, expectedCode) in new (M2M100TranslationRequest,EngineError?)[] {
            (new(full + " a"), EngineError.InputLimitExceeded), (new(new string(' ', 65537)), EngineError.InputLimitExceeded),
            (new(new string('\uFDFA',6721) + new string('a',23)), EngineError.InputLimitExceeded), (new("\uD800"),null),
            (new("x", "invalid", "zh"),null), (new("x","en","invalid"),null) })
        {
            var task = session.Submit(request);
            await Failure(task, session, InferenceTaskStatus.Failed, InferenceFailureReason.ProgramError);
            var error = (await task.Completion).Error!;
            Check.Equal(expectedCode, error.Code, "input failure code");
            if (expectedCode is null) Check.Equal(InferenceErrorKind.Argument, error.Kind, "input argument classification");
            await Retry(session, new[] { 2, 2 });
        }
        var whitespace = await Success(session.Submit(new(new string(' ',65536))));
        Check.Equal(2, whitespace.SourceTokenCount, "65536 bytes in production path");
        var max = await Success(session.Submit(new(full)));
        Check.Sequence(new[] { 2, 2 }, max.TokenIds, "max=1 under full source");
        Check.Equal(512, max.SourceTokenCount, "real 512-ID encoder input");
        Check.Equal(true, max.ForcedEos && max.ReachedTokenLimit, "EOS at one step");
        Console.WriteLine("PASS real 512-ID source, 65536-byte source, invalid Unicode/language/raw/normalized/token bounds, retry, MaxNewTokens 0/1/161");
    }
}
