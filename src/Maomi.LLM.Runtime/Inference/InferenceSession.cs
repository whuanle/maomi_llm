using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.State;

namespace Maomi.LLM.Runtime.Inference;

public abstract class InferenceSession : IAsyncDisposable
{
    internal readonly InferenceRuntime Runtime;
    internal readonly LoadedModel Model;
    internal readonly InferenceSessionOptions Options;
    internal InferenceModelLease? Lease;
    internal readonly MemoryReservation Allowance;
    internal KvCache? Cache;
    internal InferenceWork? Writer;
    internal long Revision;
    internal bool Closing, Released, NeedsContext;
    internal DateTimeOffset LastActivity;
    internal readonly TaskCompletionSource Closed = new(TaskCreationOptions.RunContinuationsAsynchronously);
    internal InferenceSession(InferenceRuntime runtime, LoadedModel model, InferenceModelLease lease,
        InferenceSessionOptions options, MemoryReservation allowance, DateTimeOffset now)
    {
        Runtime = runtime; Model = model; Lease = lease; Options = options; Allowance = allowance; LastActivity = now;
        if (options.KvCacheLayout is { } layout) Cache = new(runtime.Budget, layout);
    }
    public InferenceSessionId SessionId { get; } = new(Guid.NewGuid());
    private InferenceSequenceId _sequenceId = new(Guid.NewGuid());
    public InferenceSequenceId SequenceId
    {
        get { lock (Runtime.Gate) return _sequenceId; }
        internal set { lock (Runtime.Gate) _sequenceId = value; }
    }
    public ModelInstanceId ModelInstanceId => Model.InstanceId;
    public InferenceSessionSnapshot Snapshot => Runtime.GetSessionSnapshot(this);
    /// <summary>Idle-only explicit context reset. Changes sequence identity and increments the session revision.</summary>
    public void ResetSession() => Runtime.ResetSession(this);
    /// <summary>Start an independent sequence and keep at most this many existing
    /// zeroed KV blocks charged to the same session. Pass zero to release all blocks.</summary>
    public void ResetSession(int retainedKvBlocks) => Runtime.ResetSession(this, retainedKvBlocks);
    public ValueTask DisposeAsync() => Runtime.CloseSession(this);
}

public sealed class InferenceSession<TInput, TOutput> : InferenceSession
{
    internal readonly InferenceProgram<TInput, TOutput> Program;
    internal InferenceSession(InferenceRuntime runtime, LoadedModel model, InferenceModelLease lease,
        InferenceProgram<TInput, TOutput> program, InferenceSessionOptions options, MemoryReservation allowance, DateTimeOffset now)
        : base(runtime, model, lease, options, allowance, now) => Program = program;

    /// <summary>Claims the session writer at admission. There is no automatic idempotency or history reconstruction.</summary>
    public InferenceTask<TOutput> Submit(TInput input, InferenceSubmissionOptions? options = null, CancellationToken cancellationToken = default)
        => Runtime.Submit(this, input, options ?? new(), cancellationToken);
}
