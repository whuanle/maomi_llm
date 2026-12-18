using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Embedding.Bert;

/// <summary>Optional synchronous facade. Owns exactly one Core session and one bounded runtime.</summary>
public sealed class BertEmbeddingSession : IEmbeddingSession, IAsyncDisposable
{
    private readonly InferenceRuntime _runtime;
    private readonly InferenceSession<string, EmbeddingResult> _session;
    private readonly CpuScheduler _scheduler;
    private BertEmbeddingSession(InferenceRuntime runtime, InferenceSession<string, EmbeddingResult> session, CpuScheduler scheduler)
    { _runtime = runtime; _session = session; _scheduler = scheduler; }
    public static BertEmbeddingSession Create(LoadedModel model, ModelAdapter adapter, BertEmbeddingProgram program)
    {
        var runtime = model.CreateInferenceRuntime(new()
        {
            WorkerCount = 1, UseDedicatedWorkers = model.CpuScheduler.MaxConcurrency > 1,
            MaxQueuedTasks = 0, MaxSessions = 1, MaxTerminalRecords = 1,
            MaxWorkspaceBytes = program.WorkspaceBytes, MaxOperationStateBytes = program.OperationStateBytes,
            MaxRetainedInputBytes = 24 + 65536 * 2
        });
        try { return new(runtime, runtime.CreateSession(model, adapter, program), model.CpuScheduler); }
        catch { runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); throw; }
    }
    public InferenceSessionSnapshot Snapshot => _session.Snapshot;
    public EmbeddingResult Run(string input, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(input); cancellationToken.ThrowIfCancellationRequested();
        BertWordPieceTokenizer.ValidateInput(input, cancellationToken);
        if (_scheduler.IsExecutingOnCurrentThread) throw new InvalidOperationException("Blocking embedding Run cannot wait while holding the shared CPU permit; Submit outside the compute callback.");
        var result = _session.Submit(input, cancellationToken: cancellationToken).Completion.GetAwaiter().GetResult();
        if (result.Status == InferenceTaskStatus.Completed) return result.Output!;
        if (result.Status is InferenceTaskStatus.Cancelled or InferenceTaskStatus.TimedOut)
            throw new OperationCanceledException(result.Error?.Message, cancellationToken);
        if (result.Error?.Code is { } code) throw new EngineException(code, result.Error.Message, "inference");
        if (result.Error?.Reason == InferenceFailureReason.ResourceLimit) throw new EngineException(EngineError.BudgetExceeded, result.Error.Message, "inference");
        throw new InvalidOperationException(result.Error?.Message ?? "Embedding task failed.");
    }
    public void Dispose() => DisposeAsync().AsTask().GetAwaiter().GetResult();
    public ValueTask DisposeAsync() => _runtime.DisposeAsync();
}
