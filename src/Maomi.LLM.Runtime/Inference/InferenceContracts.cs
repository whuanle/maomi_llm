using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.State;

namespace Maomi.LLM.Runtime.Inference;

public readonly record struct ModelInstanceId(Guid Value);
public readonly record struct InferenceSessionId(Guid Value);
public readonly record struct InferenceSequenceId(Guid Value);
public readonly record struct InferenceTaskId(Guid Value);

public enum InferenceTaskStatus { Queued, Running, Completed, Failed, Cancelled, TimedOut }
public enum InferenceFailureReason { None, ResourceLimit, ProgramError, Cancelled, Timeout, SlowConsumer, DeltaTooLarge }
public enum InferenceErrorKind { None = 0, Argument = 1, ArgumentNull = 2, ArgumentOutOfRange = 3, ObjectDisposed = 4 }
public sealed record InferenceFailure(InferenceFailureReason Reason, string Message, EngineError? Code = null,
    string? ObjectName = null, InferenceErrorKind Kind = InferenceErrorKind.None, string? ParameterName = null);
public sealed record InferenceResult<TOutput>(InferenceTaskStatus Status, TOutput? Output, InferenceFailure? Error);
public sealed record InferenceTaskSnapshot(InferenceTaskId TaskId, InferenceSessionId SessionId,
    InferenceSequenceId SequenceId, ModelInstanceId ModelInstanceId, InferenceTaskStatus Status,
    bool CancellationRequested, long Revision, InferenceFailure? Error, string? ConversationId, string? RequestId);
public sealed record InferenceSessionSnapshot(InferenceSessionId SessionId, InferenceSequenceId SequenceId,
    ModelInstanceId ModelInstanceId, long Revision, int CachedTokenCount, bool Busy, bool Closing, bool NeedsContext);
public sealed record InferenceEvent(InferenceTaskId TaskId, InferenceSessionId SessionId, InferenceSequenceId SequenceId,
    long EventIndex, long Revision, string? Delta, bool IsTerminal, InferenceTaskStatus Status, InferenceFailure? Error);

/// <summary>Limits are immutable. All controlled metadata and event capacity is admitted before allocation.</summary>
public sealed record InferenceRuntimeOptions
{
    public int WorkerCount { get; init; } = 1;
    /// <summary>Run the fixed CPU workers on dedicated threads. Idle workers block until signalled.
    /// Thread stacks are managed by the OS outside the controlled tensor budget. Default uses the shared pool.</summary>
    public bool UseDedicatedWorkers { get; init; }
    /// <summary>Execute admitted work synchronously in Submit, including cooperative yields.
    /// Requires a single worker and session, zero queue capacity and non-streaming input.
    /// The caller supplies the worker thread and can cancel through the submission token.</summary>
    public bool RunOnCallingThread { get; init; }
    public int MaxQueuedTasks { get; init; } = 128;
    public int MaxSessions { get; init; } = 128;
    public long MaxRetainedInputBytes { get; init; } = 16 * 1024 * 1024;
    public int MaxWorkspaceBytes { get; init; } = 64 * 1024 * 1024;
    public long MaxOperationStateBytes { get; init; } = 64 * 1024 * 1024;
    public int StreamBufferCapacity { get; init; } = 16;
    public int MaxDeltaChars { get; init; } = 4096;
    public long MaxEventsPerTask { get; init; } = 65536;
    public long MaxStreamCharsPerTask { get; init; } = 16 * 1024 * 1024;
    public int MaxCorrelationIdChars { get; init; } = 128;
    public int MaxTerminalRecords { get; init; } = 256;
    public TimeSpan TerminalRecordTtl { get; init; } = TimeSpan.FromMinutes(5);
    public TimeSpan IdleCacheTtl { get; init; } = Timeout.InfiniteTimeSpan;
    public TimeSpan IdleSessionTtl { get; init; } = Timeout.InfiniteTimeSpan;

    internal void Validate()
    {
        if (RunOnCallingThread && (WorkerCount != 1 || MaxSessions != 1 || MaxQueuedTasks != 0 || UseDedicatedWorkers))
            throw new ArgumentException("Caller execution requires one session and worker without a queue or dedicated thread.");
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(WorkerCount);
        ArgumentOutOfRangeException.ThrowIfNegative(MaxQueuedTasks);
        ArgumentOutOfRangeException.ThrowIfNegative(MaxSessions);
        ArgumentOutOfRangeException.ThrowIfNegative(MaxRetainedInputBytes);
        ArgumentOutOfRangeException.ThrowIfNegative(MaxWorkspaceBytes);
        ArgumentOutOfRangeException.ThrowIfNegative(MaxOperationStateBytes);
        ArgumentOutOfRangeException.ThrowIfNegative(StreamBufferCapacity);
        ArgumentOutOfRangeException.ThrowIfNegative(MaxDeltaChars);
        ArgumentOutOfRangeException.ThrowIfNegative(MaxEventsPerTask);
        ArgumentOutOfRangeException.ThrowIfNegative(MaxStreamCharsPerTask);
        ArgumentOutOfRangeException.ThrowIfNegative(MaxCorrelationIdChars);
        ArgumentOutOfRangeException.ThrowIfNegative(MaxTerminalRecords);
        ValidateTtl(TerminalRecordTtl); ValidateTtl(IdleCacheTtl); ValidateTtl(IdleSessionTtl);
    }
    internal static void ValidateTtl(TimeSpan ttl) { if (ttl < TimeSpan.Zero && ttl != Timeout.InfiniteTimeSpan) throw new ArgumentOutOfRangeException(nameof(ttl)); }
}
public sealed record InferenceSessionOptions
{
    public KvCacheLayout? KvCacheLayout { get; init; }
    public string? ConversationId { get; init; }
}
public sealed record InferenceSubmissionOptions
{
    public long? ExpectedRevision { get; init; }
    public bool RebuildCache { get; init; }
    public bool Streaming { get; init; }
    public string? RequestId { get; init; }
    public TimeSpan Timeout { get; init; } = System.Threading.Timeout.InfiniteTimeSpan;
}

/// <summary>Trusted programs declare retained managed state separately from transient workspace.
/// Submitted input must be immutable or transferred to the operation until Completion.</summary>
public abstract class InferenceProgram<TInput, TOutput>
{
    public abstract int WorkspaceBytes { get; }
    public abstract long OperationStateBytes { get; }
    /// <summary>Opt in only when every successful yielded step overwrites all workspace it reads.
    /// The first step and the next task still receive zeroed storage; task completion, failure and cancellation clear it.</summary>
    public virtual bool ReuseWorkspaceAcrossYields => false;
    /// <summary>Actual task scratch, bounded by WorkspaceBytes. Evaluated before admission and CreateOperation.</summary>
    public virtual int GetWorkspaceBytes(TInput input) => WorkspaceBytes;
    /// <summary>Actual retained operation allowance, bounded by OperationStateBytes.</summary>
    public virtual long GetOperationStateBytes(TInput input) => OperationStateBytes;
    public abstract long GetInputBytes(TInput input);
    /// <summary>Release transferred input state when a task finishes before operation construction.
    /// Cleanup exceptions are suppressed so task and runtime lifetime release can complete.</summary>
    public virtual void ReleaseInput(TInput input) { }
    public abstract InferenceOperation<TOutput> CreateOperation(TInput input);
}
public abstract class InferenceOperation<TOutput> : IDisposable
{
    public abstract InferenceStep<TOutput> ExecuteStep(InferenceContext context, CancellationToken cancellationToken);
    public virtual void Dispose() { }
}
public readonly struct InferenceStep<TOutput>
{
    private InferenceStep(bool complete, TOutput? result, string? delta) { IsComplete = complete; Result = result; Delta = delta; }
    public bool IsComplete { get; }
    public TOutput? Result { get; }
    public string? Delta { get; }
    public static InferenceStep<TOutput> Yield(string? delta = null) => new(false, default, delta);
    public static InferenceStep<TOutput> Complete(TOutput result, string? delta = null) => new(true, result, delta);
}
