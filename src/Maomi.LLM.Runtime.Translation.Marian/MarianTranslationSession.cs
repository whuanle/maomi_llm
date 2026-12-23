using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

/// <summary>Deterministic greedy en-zh generation. Final allowed token is forced EOS.</summary>
public sealed record MarianTranslationSessionOptions
{
    /// <summary>Maximum existing KV blocks cleared and reused per session on reset. Defaults to zero.
    /// Each full block holds 16 tokens and costs 384 KiB plus metadata.</summary>
    public int RetainedKvBlocks { get; init; }
    public int MaxNewTokens { get; init; } = 160;
    /// <summary>Maximum projection workers including the caller. The shared model budget takes precedence.</summary>
    public int MaxProjectionThreads { get; init; } = 4;
}

/// <summary>Owned immutable output. Both token lists are defensive snapshots.</summary>
public sealed record MarianTranslationResult
{
    public MarianTranslationResult(string Text, IReadOnlyList<int> TokenIds, int SourceTokenCount, int GeneratedTokenCount, bool ReachedTokenLimit)
    {
        this.Text = Text; this.TokenIds = Array.AsReadOnly(TokenIds.ToArray());
        GeneratedTokenIds = Array.AsReadOnly(TokenIds.Skip(1).ToArray());
        this.SourceTokenCount = SourceTokenCount; this.GeneratedTokenCount = GeneratedTokenCount; this.ReachedTokenLimit = ReachedTokenLimit;
    }
    public string Text { get; }
    public IReadOnlyList<int> TokenIds { get; }
    public IReadOnlyList<int> GeneratedTokenIds { get; }
    public int SourceTokenCount { get; }
    public int GeneratedTokenCount { get; }
    public bool ReachedTokenLimit { get; }
    public int InputTokenCount => SourceTokenCount;
    public bool ForcedEos => ReachedTokenLimit;
    public void Deconstruct(out string Text, out IReadOnlyList<int> TokenIds, out int SourceTokenCount, out int GeneratedTokenCount, out bool ReachedTokenLimit)
    { Text = this.Text; TokenIds = this.TokenIds; SourceTokenCount = this.SourceTokenCount; GeneratedTokenCount = this.GeneratedTokenCount; ReachedTokenLimit = this.ReachedTokenLimit; }
}

/// <summary>Synchronous compatibility facade owning one bounded Core runtime and one inference session.</summary>
public sealed class MarianTranslationSession : IDisposable, IAsyncDisposable
{
    private readonly object _gate = new();
    private readonly InferenceRuntime _runtime;
    private readonly MarianTranslationInferenceSession _session;
    private readonly CpuScheduler _scheduler;
    private InferenceTask<MarianTranslationResult>? _active;
    private bool _closing;
    private MarianTranslationSession(InferenceRuntime runtime, MarianTranslationInferenceSession session, CpuScheduler scheduler)
    { _runtime = runtime; _session = session; _scheduler = scheduler; }
    internal static MarianTranslationSession Create(LoadedModel model, MarianTranslationSessionOptions options, ITranslationTrace? trace = null)
    {
        var program = new MarianTranslationProgram(model, options, trace);
        var runtime = model.CreateInferenceRuntime(new()
        {
            WorkerCount = 1, MaxQueuedTasks = 0, MaxSessions = 1, MaxTerminalRecords = 1,
            MaxWorkspaceBytes = program.WorkspaceBytes, MaxOperationStateBytes = program.OperationStateBytes
        });
        try { return new(runtime, new(runtime, model, program, null), model.CpuScheduler); }
        catch { runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); throw; }
    }
    public InferenceSessionSnapshot Snapshot => _session.Snapshot;
    public MarianTranslationResult Run(string input, CancellationToken cancellationToken = default)
    {
        if (_scheduler.IsExecutingOnCurrentThread)
            throw new InvalidOperationException("Synchronous translation cannot wait while holding a CPU permit; submit outside the compute callback.");
        ArgumentNullException.ThrowIfNull(input); cancellationToken.ThrowIfCancellationRequested();
        // Keep the public synchronous invalid-Unicode exception while tokenization itself remains on the worker.
        _ = new System.Text.UTF8Encoding(false, true).GetByteCount(input);
        InferenceTask<MarianTranslationResult> task;
        lock (_gate)
        {
            if (_closing) throw new EngineException(EngineError.Disposed, "Session is closing.", "session");
            task = _session.Submit(input, cancellationToken: cancellationToken); _active = task;
        }
        var result = task.Completion.GetAwaiter().GetResult();
        if (result.Status == InferenceTaskStatus.Completed) return result.Output!;
        if (result.Status is InferenceTaskStatus.Cancelled or InferenceTaskStatus.TimedOut)
            throw new OperationCanceledException(result.Error?.Message, cancellationToken);
        if (result.Error?.Code is { } code) throw new EngineException(code, result.Error.Message, "inference");
        if (result.Error?.Reason == InferenceFailureReason.ResourceLimit)
            throw new EngineException(EngineError.BudgetExceeded, result.Error.Message, "inference");
        throw new InvalidOperationException(result.Error?.Message ?? "Translation task failed.");
    }
    // Preserve synchronous Dispose's drain-without-cancellation behavior. Async Dispose follows Core close semantics.
    public void Dispose()
    {
        if (_scheduler.IsExecutingOnCurrentThread) throw new InvalidOperationException("Cannot synchronously close translation from a compute callback.");
        InferenceTask<MarianTranslationResult>? active;
        lock (_gate) { _closing = true; active = _active; }
        active?.Completion.GetAwaiter().GetResult(); _runtime.DisposeAsync().AsTask().GetAwaiter().GetResult();
    }
    public ValueTask DisposeAsync() { lock (_gate) { _closing = true; return _runtime.DisposeAsync(); } }
}

internal enum MarianTranslationCheckpoint { AfterEncoder, AfterDecoder, BeforePublish, Disposed }
internal interface ITranslationTrace
{
    void Tokens(ReadOnlySpan<int> ids);
    void Values(string name, ReadOnlySpan<float> values);
    void Checkpoint(MarianTranslationCheckpoint checkpoint, int computedTokens) { }
}
