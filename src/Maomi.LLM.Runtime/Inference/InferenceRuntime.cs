using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Inference;

/// <summary>Bounded managed orchestration. The caller owns the shared CPU scheduler and budget.</summary>
public sealed partial class InferenceRuntime : IAsyncDisposable
{
    internal readonly object Gate = new();
    internal readonly MemoryBudget Budget;
    internal readonly InferenceRuntimeOptions Options;
    internal readonly TimeProvider Clock;
    private readonly MemoryReservation _metadata;
    private readonly Dictionary<InferenceSessionId, InferenceSession> _sessions;
    private readonly Dictionary<InferenceTaskId, InferenceWork> _tasks;
    private readonly Dictionary<InferenceTaskId, TerminalRecord> _terminal;
    private readonly LinkedList<InferenceWork> _ready;
    private readonly LinkedList<TerminalRecord> _terminalOrder;
    private readonly SemaphoreSlim _wake;
    private readonly Task[] _workers;
    private readonly InferenceScratch[] _scratch;
    private bool _closing;
    private long _retainedInputBytes;
    // A closing session releases its model lease just before publishing
    // completion. Caller-owned work has no background worker to join there.
    private int _callerTasks;
    private TaskCompletionSource? _callerDrain;
    private Task? _disposeTask;
    internal static readonly AsyncLocal<InferenceWork?> Executing = new();
    private sealed record TerminalRecord(InferenceTaskSnapshot Snapshot, DateTimeOffset FinishedAt);

    public InferenceRuntime(MemoryBudget budget, InferenceRuntimeOptions options, TimeProvider? timeProvider = null)
    {
        ArgumentNullException.ThrowIfNull(budget); ArgumentNullException.ThrowIfNull(options); options.Validate();
        Budget = budget; Options = options; Clock = timeProvider ?? TimeProvider.System;
        int admitted = checked(options.WorkerCount + options.MaxQueuedTasks);
        long metadata = checked(4096L + options.WorkerCount * 2048L + options.MaxSessions * 256L + admitted * 256L +
            options.MaxTerminalRecords * (2048L + options.MaxCorrelationIdChars * 4L));
        _metadata = budget.Reserve(metadata);
        int launched = 0;
        try
        {
            _sessions = new(options.MaxSessions); _tasks = new(admitted); _terminal = new(options.MaxTerminalRecords);
            _ready = new(); _terminalOrder = new(); _wake = new(0, options.WorkerCount);
            _workers = options.RunOnCallingThread ? [] : new Task[options.WorkerCount]; _scratch = new InferenceScratch[admitted];
            for (int i = 0; i < _scratch.Length; i++) _scratch[i] = new();
            // Only the fixed worker set is launched. No per-request tasks or global ThreadPool overrides.
            for (int i = 0; i < _workers.Length; i++)
            {
                _workers[i] = options.UseDedicatedWorkers
                    ? Task.Factory.StartNew(WorkerLoop, CancellationToken.None,
                        TaskCreationOptions.LongRunning | TaskCreationOptions.DenyChildAttach, TaskScheduler.Default).Unwrap()
                    : Task.Run(WorkerLoop);
                launched++;
            }
        }
        catch
        {
            lock (Gate) _closing = true;
            for (int i = 0; i < launched; i++) SignalWorker();
            for (int i = 0; i < launched; i++) _workers![i].GetAwaiter().GetResult();
            if (_scratch is not null) foreach (var scratch in _scratch) scratch?.Dispose();
            _wake?.Dispose(); _metadata.Dispose(); throw;
        }
    }
    public int ActiveTaskCount { get { lock (Gate) return _tasks.Count; } }
    public int SessionCount { get { lock (Gate) return _sessions.Count; } }
    public long RetainedInputBytes { get { lock (Gate) return _retainedInputBytes; } }
    public int TerminalRecordCount { get { lock (Gate) { ExpireTerminal(); return _terminal.Count; } } }

    public InferenceSession<TInput, TOutput> CreateSession<TInput, TOutput>(LoadedModel model, ModelAdapter adapter,
        InferenceProgram<TInput, TOutput> program, InferenceSessionOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(model); ArgumentNullException.ThrowIfNull(adapter); ArgumentNullException.ThrowIfNull(program);
        options ??= new(); ValidateCorrelation(options.ConversationId); MaintainIdleResources();
        // Exact model/adapter/budget validation occurs before allocating session metadata or claiming a slot.
        // The lightweight lease itself performs these checks before its zero-byte slot reservation.
        InferenceModelLease? lease = null;
        MemoryReservation? allowance = null;
        InferenceSession<TInput, TOutput>? session = null;
        try
        {
            lock (Gate)
            {
                ThrowIfClosing();
                if (_sessions.Count >= Options.MaxSessions) throw Resource("Runtime session limit exceeded.");
                lease = model.AcquireInferenceLease(Budget, adapter);
                allowance = Budget.Reserve(checked(1024L + (options.ConversationId?.Length ?? 0) * 2L));
                session = new(this, model, lease, program, options, allowance, Clock.GetUtcNow());
                _sessions.Add(session.SessionId, session); return session;
            }
        }
        catch { try { session?.Cache?.Dispose(); } finally { try { allowance?.Dispose(); } finally { lease?.Dispose(); } } throw; }
    }

    internal InferenceTask<TOutput> Submit<TInput, TOutput>(InferenceSession<TInput, TOutput> session, TInput input,
        InferenceSubmissionOptions options, CancellationToken cancellationToken)
    {
        if (Options.RunOnCallingThread && (Executing.Value is { Finished: false } || Budget.CpuScheduler.IsExecutingOnCurrentThread))
            throw new InvalidOperationException("Cannot start synchronous inference inside another compute callback.");
        if (Options.RunOnCallingThread && options.Streaming)
            throw new ArgumentException("Streaming requires a background worker.", nameof(options));
        ValidateCorrelation(options.RequestId); InferenceRuntimeOptions.ValidateTtl(options.Timeout);
        if (options.Timeout > TimeSpan.FromMilliseconds(uint.MaxValue - 1)) throw new ArgumentOutOfRangeException(nameof(options), "Timeout exceeds the timer range.");
        // These trusted user declarations run outside every metadata lock. Admission precedes CreateOperation.
        int maximumWorkspace = session.Program.WorkspaceBytes; long maximumState = session.Program.OperationStateBytes;
        bool reuseWorkspaceAcrossYields = session.Program.ReuseWorkspaceAcrossYields;
        int workspace = session.Program.GetWorkspaceBytes(input); long state = session.Program.GetOperationStateBytes(input);
        long inputBytes = session.Program.GetInputBytes(input);
        if (maximumWorkspace < 0 || maximumState < 0 || workspace < 0 || state < 0 || inputBytes < 0)
            throw new ArgumentOutOfRangeException(nameof(input), "Program memory declarations cannot be negative.");
        if (workspace > maximumWorkspace || state > maximumState) throw Resource("Input resource declarations exceed program maxima.");
        if (workspace > Options.MaxWorkspaceBytes || state > Options.MaxOperationStateBytes) throw Resource("Program resource declarations exceed runtime limits.");
        long bytes;
        try { bytes = checked(2048L + state + inputBytes + (options.RequestId?.Length ?? 0) * 2L +
            (options.Streaming ? (Options.StreamBufferCapacity + 1L) * (256L + Options.MaxDeltaChars * 2L) : 0)); }
        catch (OverflowException) { throw Resource("Task allowance overflow."); }
        MaintainIdleResources();
        DateTimeOffset? deadlineAt = options.Timeout == Timeout.InfiniteTimeSpan ? null : Clock.GetUtcNow();
        DateTimeOffset submittedAt = Clock.GetUtcNow();
        InferenceWork<TInput, TOutput> work;
        InferenceTask<TOutput> handle;
        InferenceWork<TInput, TOutput>? provisional = null;
        try
        {
            lock (Gate)
            {
                ThrowIfClosing(); EnsureOpen(session);
                if (session.Writer is not null) throw new EngineException(EngineError.SessionBusy, "Session already has an admitted task.", "session");
                if (options.ExpectedRevision is { } revision && revision != session.Revision) throw new EngineException(EngineError.StaleSessionRevision, "Stale session revision.", "session");
                if (session.NeedsContext && !options.RebuildCache) throw new EngineException(EngineError.ContextRequired, "Session cache expired; explicitly request RebuildCache or ResetSession.", "session");
                if (_tasks.Count >= (long)Options.WorkerCount + Options.MaxQueuedTasks) throw Resource("Runtime task admission is full.");
                if (inputBytes > Options.MaxRetainedInputBytes - _retainedInputBytes) throw Resource("Retained input limit exceeded.");
                InferenceScratch? arena = null;
                for (int index = 0; index < _scratch.Length; index++)
                {
                    if (!_scratch[index].Claimed) { arena = _scratch[index]; break; }
                }
                if (arena is null) throw new EngineException(EngineError.BudgetExceeded, "Runtime scratch admission is full.", "inference");
                long scratchAdmission = arena.Claim(workspace);
                MemoryReservation allowance;
                try { allowance = Budget.Reserve(checked(bytes + scratchAdmission)); }
                catch (OverflowException) { arena.Claimed = false; throw Resource("Task allowance overflow."); }
                catch { arena.Claimed = false; throw; }
                try
                {
                    work = new(this, session, input, workspace, reuseWorkspaceAcrossYields, inputBytes, allowance, options, deadlineAt);
                    provisional = work; handle = new(work);
                    work.Scratch = arena;
                    _tasks.Add(work.TaskId, work);
                    session.Writer = work; session.LastActivity = submittedAt;
                    _retainedInputBytes = checked(_retainedInputBytes + inputBytes);
                    if (Options.RunOnCallingThread) _callerTasks++;
                }
                catch
                {
                    if (provisional is not null)
                    {
                        if (provisional.QueueNode is { } node) _ready.Remove(node);
                        _tasks.Remove(provisional.TaskId);
                    }
                    arena.Claimed = false;
                    allowance.Dispose(); throw;
                }
            }
        }
        catch
        {
            provisional?.ClearRetainedInput();
            provisional?.Stop.Dispose();
            throw;
        }
        Exception? attachmentFailure = null;
        try { work.AttachCancellation(cancellationToken); }
        catch (Exception error) { attachmentFailure = error; }
        bool finish;
        lock (Gate)
        {
            finish = attachmentFailure is not null || work.CancellationRequested;
            if (finish) work.Finishing = true;
            else work.QueueNode = _ready.AddLast(work);
        }
        if (finish) Finish(work, false, attachmentFailure);
        else if (Options.RunOnCallingThread) WorkerLoop(work).GetAwaiter().GetResult();
        else SignalWorker();
        return handle;
    }

    public bool TryGetTask(InferenceTaskId taskId, out InferenceTaskSnapshot? snapshot)
    {
        lock (Gate)
        {
            ExpireTerminal();
            if (_tasks.TryGetValue(taskId, out var work)) { snapshot = Snapshot(work); return true; }
            if (_terminal.TryGetValue(taskId, out var record)) { snapshot = record.Snapshot; return true; }
            snapshot = null; return false;
        }
    }
    public bool Cancel(InferenceTaskId taskId)
    {
        InferenceWork? work; lock (Gate) _tasks.TryGetValue(taskId, out work);
        return work is not null && RequestCancellation(work, InferenceFailureReason.Cancelled);
    }
    internal InferenceTaskSnapshot GetTaskSnapshot(InferenceWork work) { lock (Gate) return Snapshot(work); }
    private static InferenceTaskSnapshot Snapshot(InferenceWork work) => new(work.TaskId, work.SessionId, work.SequenceId,
        work.ModelInstanceId, work.Status, work.CancellationRequested, work.Revision, work.Failure, work.ConversationId, work.RequestId);
    internal InferenceSessionSnapshot GetSessionSnapshot(InferenceSession session)
    {
        lock (Gate) return new(session.SessionId, session.SequenceId, session.ModelInstanceId, session.Revision,
            session.Cache?.CommittedTokenCount ?? 0, session.Writer is not null, session.Closing, session.NeedsContext);
    }
    private void ValidateCorrelation(string? id) { if (id?.Length > Options.MaxCorrelationIdChars) throw new ArgumentException("Correlation ID exceeds its bounded character allowance.", nameof(id)); }
    private void ThrowIfClosing() { if (_closing) throw new EngineException(EngineError.Disposed, "Inference runtime is closing.", "runtime"); }
    private static void EnsureOpen(InferenceSession session) { if (session.Closing) throw new EngineException(EngineError.Disposed, "Session is closing.", "session"); }
    private static EngineException Resource(string message) => new(EngineError.BudgetExceeded, message, "inference");
    private void SignalWorker()
    {
        // Cancelled queue entries must not accumulate unbounded stale wake permits behind a blocked step.
        if (_wake.CurrentCount == Options.WorkerCount) return;
        try { _wake.Release(); } catch (SemaphoreFullException) { } catch (ObjectDisposedException) { }
    }
}
