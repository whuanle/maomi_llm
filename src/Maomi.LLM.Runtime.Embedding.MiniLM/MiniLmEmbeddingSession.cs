using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding.MiniLM;

/// <summary>Synchronous compatibility facade over a Core task session. Owns its bounded runtime.</summary>
public sealed class MiniLmEmbeddingSession : IEmbeddingSession, IAsyncDisposable
{
    private readonly InferenceRuntime _runtime;
    private readonly InferenceSession<string, EmbeddingResult> _session;
    private readonly CpuScheduler _scheduler;
    private MiniLmEmbeddingSession(InferenceRuntime runtime, InferenceSession<string, EmbeddingResult> session, CpuScheduler scheduler)
    { _runtime = runtime; _session = session; _scheduler = scheduler; }

    internal static MiniLmEmbeddingSession Create(LoadedModel model, EmbeddingSessionOptions? options = null,
        IEmbeddingTrace? trace = null, IEmbeddingCheckpoint? checkpoint = null, CancellationToken constructionToken = default)
    {
        // Check adapter before allocating runtime metadata, preserving wrong-kind factory behavior.
        var program = new MiniLmEmbeddingProgram(model, options, trace, checkpoint);
        InferenceRuntime runtime = model.CreateInferenceRuntime(new()
        {
            WorkerCount = 1, UseDedicatedWorkers = model.CpuScheduler.MaxConcurrency > 1,
            MaxQueuedTasks = 0, MaxSessions = 1, MaxTerminalRecords = 1,
            MaxWorkspaceBytes = program.WorkspaceBytes, MaxOperationStateBytes = program.OperationStateBytes,
            MaxRetainedInputBytes = 24 + 65536 * 2
        });
        try
        {
            var session = runtime.CreateSession(model, MiniLmEmbeddingRuntime.For(model), program);
            checkpoint?.Visit(EmbeddingCheckpoint.Constructing); constructionToken.ThrowIfCancellationRequested();
            return new(runtime, session, model.CpuScheduler);
        }
        catch { runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); throw; }
    }
    public InferenceSessionSnapshot Snapshot => _session.Snapshot;

    public EmbeddingResult Run(string input, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(input); cancellationToken.ThrowIfCancellationRequested();
        BertWordPieceTokenizer.ValidateInput(input, cancellationToken);
        if (_scheduler.IsExecutingOnCurrentThread)
            throw new InvalidOperationException("A synchronous MiniLM Run cannot wait while holding the shared CPU permit. Submit through a host-owned InferenceRuntime outside the compute callback.");
        InferenceResult<EmbeddingResult> result = _session.Submit(input, cancellationToken: cancellationToken).Completion.GetAwaiter().GetResult();
        if (result.Status == InferenceTaskStatus.Completed) return result.Output!;
        if (result.Status is InferenceTaskStatus.Cancelled or InferenceTaskStatus.TimedOut)
            throw new OperationCanceledException(result.Error?.Message, cancellationToken);
        if (result.Error?.Code is { } code) throw new EngineException(code, result.Error.Message, "inference");
        if (result.Error?.Reason == InferenceFailureReason.ResourceLimit)
            throw new EngineException(EngineError.BudgetExceeded, result.Error.Message, "inference");
        throw new InvalidOperationException(result.Error?.Message ?? "MiniLM task failed.");
    }
    /// <summary>Closes admission, cancels active work and joins all owned workers and resources.</summary>
    public void Dispose() => DisposeAsync().AsTask().GetAwaiter().GetResult();
    public ValueTask DisposeAsync() => _runtime.DisposeAsync();
}
internal interface IEmbeddingTrace
{
    void Tokens(ReadOnlySpan<int> ids, bool truncated);
    // -1: normalized embeddings, 0..5: corresponding post-LN layer output.
    void Hidden(int layer, ReadOnlySpan<float> hidden);
}
internal enum EmbeddingCheckpoint { Constructing, BeforePublish }
internal interface IEmbeddingCheckpoint { void Visit(EmbeddingCheckpoint checkpoint); }
