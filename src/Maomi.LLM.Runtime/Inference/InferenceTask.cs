using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.State;

namespace Maomi.LLM.Runtime.Inference;

public sealed class InferenceTask<TOutput>
{
    private readonly InferenceWork<TOutput> _work;
    internal InferenceTask(InferenceWork<TOutput> work) => _work = work;
    public InferenceTaskId TaskId => _work.TaskId;
    public InferenceTaskSnapshot Snapshot => _work.Runtime.GetTaskSnapshot(_work);
    public Task<InferenceResult<TOutput>> Completion => _work.Completion.Task;
    public IAsyncEnumerable<InferenceEvent> Events => _work.ReadEvents();
    public bool Cancel() => _work.Runtime.RequestCancellation(_work, InferenceFailureReason.Cancelled);
}

internal abstract class InferenceWork
{
    internal readonly InferenceRuntime Runtime;
    internal InferenceSession? Session;
    internal readonly InferenceTaskId TaskId = new(Guid.NewGuid());
    internal readonly InferenceSessionId SessionId;
    internal readonly InferenceSequenceId SequenceId;
    internal readonly ModelInstanceId ModelInstanceId;
    internal readonly string? ConversationId, RequestId;
    internal readonly int WorkspaceBytes;
    internal readonly bool ReuseWorkspaceAcrossYields;
    internal readonly long InputBytes;
    internal readonly MemoryReservation Allowance;
    internal InferenceScratch Scratch = null!;
    internal readonly CancellationTokenSource Stop = new();
    internal readonly object CancellationGate = new();
    internal bool CancellationNotificationsSealed; // protected by CancellationGate
    internal readonly InferenceSubmissionOptions Options;
    internal readonly DateTimeOffset? Deadline;
    internal LinkedListNode<InferenceWork>? QueueNode;
    internal KvCacheTransaction? Transaction;
    internal InferenceTaskStatus Status = InferenceTaskStatus.Queued;
    internal InferenceFailure? Failure;
    internal bool CancellationRequested, Finishing, DecisionMade, Started, StepComplete;
    internal volatile bool Finished;
    internal long Revision;
    internal InferenceFailureReason CancellationReason;
    private readonly Channel<InferenceEvent>? _events;
    private int _bufferedData;
    private long _eventIndex;
    private long _streamChars;
    private readonly object _attachmentGate = new();
    private CancellationTokenRegistration _registration;
    private ITimer? _timer;
    private bool _attachmentsClosed;

    internal InferenceWork(InferenceRuntime runtime, InferenceSession session, int workspaceBytes, bool reuseWorkspaceAcrossYields,
        long inputBytes, MemoryReservation allowance, InferenceSubmissionOptions options, DateTimeOffset? deadlineAt)
    {
        Runtime = runtime; Session = session; SessionId = session.SessionId; SequenceId = session.SequenceId;
        ModelInstanceId = session.ModelInstanceId; ConversationId = session.Options.ConversationId; RequestId = options.RequestId;
        WorkspaceBytes = workspaceBytes; ReuseWorkspaceAcrossYields = reuseWorkspaceAcrossYields;
        InputBytes = inputBytes; Allowance = allowance; Options = options; Revision = session.Revision;
        Deadline = deadlineAt is { } value ? value + options.Timeout : null;
        if (options.Streaming) _events = Channel.CreateBounded<InferenceEvent>(new BoundedChannelOptions(checked(runtime.Options.StreamBufferCapacity + 1))
        { SingleReader = false, SingleWriter = false, AllowSynchronousContinuations = false, FullMode = BoundedChannelFullMode.Wait });
    }
    internal void AttachCancellation(CancellationToken token)
    {
        CancellationTokenRegistration registration = default;
        ITimer? timer = null;
        try
        {
            if (token.CanBeCanceled) registration = token.UnsafeRegister(static state => { var work = (InferenceWork)state!; work.Runtime.RequestCancellation(work, InferenceFailureReason.Cancelled); }, this);
            if (Options.Timeout != Timeout.InfiniteTimeSpan)
            {
                TimeSpan remaining = Deadline!.Value - Runtime.Clock.GetUtcNow();
                timer = Runtime.Clock.CreateTimer(static state => { var work = (InferenceWork)state!; work.Runtime.RequestCancellation(work, InferenceFailureReason.Timeout); }, this,
                    remaining > TimeSpan.Zero ? remaining : TimeSpan.Zero, Timeout.InfiniteTimeSpan);
            }
            lock (_attachmentGate)
            {
                if (!_attachmentsClosed) { _registration = registration; _timer = timer; registration = default; timer = null; }
            }
        }
        finally { registration.Dispose(); timer?.Dispose(); }
    }
    internal void CloseAttachments()
    {
        CancellationTokenRegistration registration; ITimer? timer;
        lock (_attachmentGate) { _attachmentsClosed = true; registration = _registration; _registration = default; timer = _timer; _timer = null; }
        // Non-blocking unregister avoids waiting for a callback which is itself finishing queued work.
        registration.Unregister(); timer?.Dispose();
    }
    internal bool PublishDelta(string? delta)
    {
        if (_events is null || delta is null) return true;
        if (delta.Length > Runtime.Options.MaxDeltaChars) { CancellationReason = InferenceFailureReason.DeltaTooLarge; CancellationRequested = true; return false; }
        if (_eventIndex >= Runtime.Options.MaxEventsPerTask || delta.Length > Runtime.Options.MaxStreamCharsPerTask - _streamChars)
        { CancellationReason = InferenceFailureReason.ResourceLimit; CancellationRequested = true; return false; }
        if (_bufferedData >= Runtime.Options.StreamBufferCapacity) { CancellationReason = InferenceFailureReason.SlowConsumer; CancellationRequested = true; return false; }
        if (!_events.Writer.TryWrite(NewEvent(delta, false))) throw new InvalidOperationException("Reserved data event capacity was lost.");
        _bufferedData++; _streamChars += delta.Length; return true;
    }
    internal void PublishTerminal()
    {
        if (_events is null) return;
        try { _events.Writer.TryWrite(NewEvent(null, true)); }
        catch (Exception) { /* Under actual allocation failure, still close the stream and resolve Completion. */ }
        finally { _events.Writer.TryComplete(); }
    }
    private InferenceEvent NewEvent(string? delta, bool terminal) => new(TaskId, SessionId, SequenceId, _eventIndex++, Revision, delta, terminal, Status, Failure);
    internal async IAsyncEnumerable<InferenceEvent> ReadEvents([EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        if (_events is null) yield break;
        while (await _events.Reader.WaitToReadAsync(cancellationToken).ConfigureAwait(false))
        {
            InferenceEvent? item;
            lock (Runtime.Gate)
            {
                if (!_events.Reader.TryRead(out item)) continue;
                if (!item.IsTerminal) _bufferedData--;
            }
            yield return item;
        }
    }
    internal abstract void CreateOperation();
    internal abstract bool Step(InferenceScope scope);
    internal abstract string? Delta { get; }
    internal abstract void ClearDelta();
    internal abstract void DisposeOperation();
    internal abstract void ClearRetainedInput();
    internal abstract void ResolveCompletion();
}

internal abstract class InferenceWork<TOutput> : InferenceWork
{
    internal readonly TaskCompletionSource<InferenceResult<TOutput>> Completion = new(TaskCreationOptions.RunContinuationsAsynchronously);
    protected InferenceWork(InferenceRuntime runtime, InferenceSession session, int workspace, bool reuseWorkspaceAcrossYields,
        long inputBytes, MemoryReservation allowance, InferenceSubmissionOptions options, DateTimeOffset? deadlineAt)
        : base(runtime, session, workspace, reuseWorkspaceAcrossYields, inputBytes, allowance, options, deadlineAt) { }
}
internal sealed class InferenceWork<TInput, TOutput> : InferenceWork<TOutput>
{
    private TInput? _input;
    private InferenceProgram<TInput, TOutput>? _program;
    private InferenceOperation<TOutput>? _operation;
    private InferenceStep<TOutput> _step;
    internal InferenceWork(InferenceRuntime runtime, InferenceSession<TInput, TOutput> session, TInput input, int workspace,
        bool reuseWorkspaceAcrossYields, long inputBytes, MemoryReservation allowance, InferenceSubmissionOptions options,
        DateTimeOffset? deadlineAt)
        : base(runtime, session, workspace, reuseWorkspaceAcrossYields, inputBytes, allowance, options, deadlineAt)
    { _input = input; _program = session.Program; }
    internal override void CreateOperation() { _operation = _program!.CreateOperation(_input!) ?? throw new InvalidOperationException("Program returned a null operation."); _input = default; _program = null; }
    internal override bool Step(InferenceScope scope)
    {
        _step = _operation!.ExecuteStep(new(scope), Stop.Token);
        if (!Options.Streaming) ClearDelta();
        return _step.IsComplete;
    }
    internal override string? Delta => _step.Delta;
    internal override void ClearDelta() => _step = _step.IsComplete ? InferenceStep<TOutput>.Complete(_step.Result!) : InferenceStep<TOutput>.Yield();
    internal override void DisposeOperation() { var operation = _operation; _operation = null; operation?.Dispose(); }
    internal override void ClearRetainedInput()
    {
        InferenceProgram<TInput, TOutput>? program = _program;
        TInput? input = _input;
        _input = default;
        _program = null;
        if (program is not null)
        {
            try { program.ReleaseInput(input!); }
            catch (Exception) { }
        }
    }
    internal override void ResolveCompletion()
    {
        TOutput? output = Status == InferenceTaskStatus.Completed ? _step.Result : default;
        _step = default;
        Completion.TrySetResult(new(Status, output, Failure));
    }
}
