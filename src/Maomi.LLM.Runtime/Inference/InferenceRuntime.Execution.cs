namespace Maomi.LLM.Runtime.Inference;

public sealed partial class InferenceRuntime
{
    internal bool RequestCancellation(InferenceWork work, InferenceFailureReason reason)
    {
        bool finish = false;
        lock (Gate)
        {
            if (work.DecisionMade || work.Finished) return false;
            if (!work.CancellationRequested) { work.CancellationRequested = true; work.CancellationReason = reason; }
            // The synchronous owner must join cancellation callbacks and publish
            // the terminal state before returning, even between yielded steps.
            if (!Options.RunOnCallingThread && work.QueueNode is { } node) { _ready.Remove(node); work.QueueNode = null; work.Finishing = true; finish = true; }
        }
        SignalCancellation(work);
        if (finish) Finish(work, false, null);
        return true;
    }
    private static void SignalCancellation(InferenceWork work)
    {
        InferenceWork? previous = Executing.Value; Executing.Value = work;
        try { lock (work.CancellationGate) { if (!work.CancellationNotificationsSealed) work.Stop.Cancel(); } }
        catch (AggregateException) { /* Caller callbacks cannot strand runtime cleanup. */ } catch (ObjectDisposedException) { }
        finally { Executing.Value = previous; }
    }
    private Task WorkerLoop() => WorkerLoop(null);

    private async Task WorkerLoop(InferenceWork? callerWork)
    {
        while (true)
        {
            LinkedListNode<InferenceWork>? node;
            lock (Gate)
            {
                // After completion a newly admitted writer runs on its own caller.
                if (callerWork is not null && _ready.First?.Value != callerWork) return;
                node = _ready.First;
                if (node is null)
                {
                    if (_closing) return;
                }
                else
                {
                    _ready.RemoveFirst();
                    node.Value.QueueNode = null;
                    node.Value.Status = InferenceTaskStatus.Running;
                }
            }
            if (node is null)
            {
                // Dedicated loops must never yield their thread to the shared pool.
                if (Options.UseDedicatedWorkers) _wake.Wait();
                else await _wake.WaitAsync().ConfigureAwait(false);
                continue;
            }
            InferenceWork work = node.Value;
            bool complete = false; Exception? failure = null;
            InferenceWork? previous = Executing.Value; Executing.Value = work;
            try
            {
                CheckDeadline(work);
                work.Stop.Token.ThrowIfCancellationRequested();
                Budget.CpuScheduler.Execute(work, static (state, _) => ExecuteStep(state), work.Stop.Token);
                complete = work.StepComplete;
            }
            catch (Exception error) { failure = error; }
            finally { Executing.Value = previous; }
            bool finish;
            lock (Gate)
            {
                CheckDeadlineUnderLock(work);
                try { if (failure is null && !work.CancellationRequested) work.PublishDelta(work.Delta); }
                catch (Exception error) { failure ??= error; }
                work.ClearDelta();
                finish = complete || failure is not null || work.CancellationRequested;
                if (finish) work.Finishing = true;
                else
                {
                    // The worker exclusively owns the detached node until it yields.
                    work.Status = InferenceTaskStatus.Queued;
                    _ready.AddLast(node);
                    work.QueueNode = node;
                }
            }
            if (finish) { if (work.CancellationRequested) SignalCancellation(work); Finish(work, complete, failure); }
            // A single worker checks the ready queue on its next iteration.
            // Signalling itself repeatedly would saturate the wake semaphore.
            else if (Options.WorkerCount > 1) SignalWorker();
        }
    }
    private static void ExecuteStep(InferenceWork work)
    {
        // Workspace is already reserved at submission; allocation precedes operation construction.
        byte[] workspace = work.Scratch.Rent(work.WorkspaceBytes, work.Allowance);
        bool succeeded = false;
        work.StepComplete = false;
        try
        {
            if (!work.Started)
            {
                work.Started = true;
                InferenceSession session = work.Session!;
                if (session.Cache is { } cache) work.Transaction = cache.BeginTransaction(cache.Revision);
                work.CreateOperation();
            }
            InferenceScope scope = new(work, work.Session!, workspace);
            try { work.StepComplete = work.Step(scope); }
            finally { scope.Active = false; }
            succeeded = true;
        }
        finally { work.Scratch.Return(!succeeded || work.StepComplete || !work.ReuseWorkspaceAcrossYields); }
    }
    private void CheckDeadline(InferenceWork work)
    {
        bool cancel;
        lock (Gate) { CheckDeadlineUnderLock(work); cancel = work.CancellationRequested; }
        if (cancel) SignalCancellation(work);
    }
    private void CheckDeadlineUnderLock(InferenceWork work)
    {
        if (!work.CancellationRequested && work.Deadline is { } deadline && Clock.GetUtcNow() >= deadline)
        { work.CancellationRequested = true; work.CancellationReason = InferenceFailureReason.Timeout; }
    }

    // Invoked only by the owner of a finishing work item. No program/cancellation callbacks run under Gate.
    private void Finish(InferenceWork work, bool complete, Exception? failure)
    {
        InferenceWork? previous = Executing.Value; Executing.Value = work;
        InferenceFailure? failureInfo;
        try
        {
            // Join notifications already in progress, then prevent new token callbacks from racing operation disposal.
            // Late requests may still win the outcome decision below, but need no notification once steps have exited.
            lock (work.CancellationGate) { work.CancellationNotificationsSealed = true; work.Stop.Dispose(); }
            try { work.DisposeOperation(); }
            catch (Exception error) { failure ??= error; }
            try { work.CloseAttachments(); }
            catch (Exception error) { failure ??= error; }
        }
        finally { Executing.Value = previous; }
        // All virtual exception diagnostics execute before acquiring Gate.
        failureInfo = failure is null ? null : ClassifySafely(work, failure);
        InferenceSession session = work.Session!;
        Exception? commitFailure = null;
        lock (Gate)
        {
            // This is the single cancellation-versus-success decision, after user disposal has finished.
            CheckDeadlineUnderLock(work);
            if (failure is null && complete && !work.CancellationRequested)
            {
                try { long revision = checked(session.Revision + 1); work.Transaction?.Commit(); session.Revision = revision; session.NeedsContext = false; work.Status = InferenceTaskStatus.Completed; }
                catch (Exception error) { failure = commitFailure = error; }
            }
            if (work.Status != InferenceTaskStatus.Completed)
            {
                if (failure is not null && failure is not OperationCanceledException) { work.Status = InferenceTaskStatus.Failed; work.Failure = failureInfo; }
                else if (work.CancellationRequested)
                {
                    work.Status = work.CancellationReason == InferenceFailureReason.Timeout ? InferenceTaskStatus.TimedOut :
                        work.CancellationReason is InferenceFailureReason.SlowConsumer or InferenceFailureReason.DeltaTooLarge or InferenceFailureReason.ResourceLimit ? InferenceTaskStatus.Failed : InferenceTaskStatus.Cancelled;
                    work.Failure = new(work.CancellationReason, work.CancellationReason switch
                    { InferenceFailureReason.Timeout => "Task deadline exceeded.", InferenceFailureReason.SlowConsumer => "Streaming consumer buffer is full.", InferenceFailureReason.DeltaTooLarge => "Delta exceeds the character limit.", InferenceFailureReason.ResourceLimit => "Task streaming event or character limit exceeded.", _ => "Task cancellation requested." });
                }
                else { work.Status = InferenceTaskStatus.Failed; work.Failure = failureInfo ?? new(InferenceFailureReason.ProgramError, "Task ended without a result."); }
            }
            work.Revision = session.Revision;
            work.DecisionMade = true;
        }
        if (commitFailure is not null) { InferenceFailure info = ClassifySafely(work, commitFailure); lock (Gate) work.Failure = info; }
        // Rollback and all lifetime releases precede Completion, including a closing session's final model lease.
        try { work.Transaction?.Dispose(); }
        catch (Exception error) { InferenceFailure info = ClassifySafely(work, error); lock (Gate) { work.Status = InferenceTaskStatus.Failed; work.Failure ??= info; } }
        finally { work.Transaction = null; }
        work.ClearRetainedInput(); work.Allowance.Dispose();
        work.Scratch.Release();
        bool closeSession;
        lock (Gate)
        {
            session.Writer = null; session.LastActivity = Clock.GetUtcNow();
            _tasks.Remove(work.TaskId); _retainedInputBytes -= work.InputBytes;
            work.Finished = true; work.Session = null;
            // A terminal diagnostic allocation failure must not retain a writer/result or kill a worker.
            try { AddTerminal(Snapshot(work)); } catch (Exception) { _terminal.Clear(); _terminalOrder.Clear(); }
            closeSession = session.Closing;
        }
        if (closeSession) ReleaseSession(session);
        try { lock (Gate) work.PublishTerminal(); }
        finally
        {
            work.ResolveCompletion();
            if (Options.RunOnCallingThread)
            {
                lock (Gate)
                {
                    if (--_callerTasks == 0) _callerDrain?.TrySetResult();
                }
            }
        }
    }

    private static InferenceFailure Classify(Exception error)
    {
        string message;
        try { string raw = error.Message; message = raw.Length <= 512 ? raw : raw[..512]; }
        catch (Exception) { message = "Program failure (exception diagnostics unavailable)."; }
        static string? Bound(string? value) => value is null || value.Length <= 128 ? value : value[..128];
        string? objectName = null, parameter = null; InferenceErrorKind kind = InferenceErrorKind.None;
        try
        {
            objectName = Bound((error as EngineException)?.ObjectName ?? (error as ObjectDisposedException)?.ObjectName);
            parameter = Bound((error as ArgumentException)?.ParamName);
            kind = error switch { ObjectDisposedException => InferenceErrorKind.ObjectDisposed, ArgumentNullException => InferenceErrorKind.ArgumentNull,
                ArgumentOutOfRangeException => InferenceErrorKind.ArgumentOutOfRange, ArgumentException => InferenceErrorKind.Argument, _ => InferenceErrorKind.None };
        }
        catch (Exception) { /* Diagnostics cannot retain a writer or exception object. */ }
        return new(error is OutOfMemoryException or EngineException { Code: EngineError.BudgetExceeded } ? InferenceFailureReason.ResourceLimit : InferenceFailureReason.ProgramError,
            message, (error as EngineException)?.Code, objectName, kind, parameter);
    }
    private static InferenceFailure ClassifySafely(InferenceWork work, Exception error)
    {
        InferenceWork? previous = Executing.Value; Executing.Value = work;
        try { return Classify(error); }
        finally { Executing.Value = previous; }
    }
}
