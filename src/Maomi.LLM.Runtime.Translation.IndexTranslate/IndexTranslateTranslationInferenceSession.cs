using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;


namespace Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

/// <summary>Reusable Core inference session. Each admitted translation starts an independent sequence.</summary>
public sealed class IndexTranslateTranslationInferenceSession : IAsyncDisposable
{
    private readonly object _gate = new();
    private readonly int _retainedKvBlocks;
    private readonly InferenceSession<IndexTranslateTranslationRequest, IndexTranslateTranslationResult> _session;

    internal IndexTranslateTranslationInferenceSession(InferenceRuntime runtime, LoadedModel model,
        IndexTranslateTranslationProgram program, string? conversationId)
    {
        _retainedKvBlocks = program.RetainedKvBlocks;
        _session = runtime.CreateSession(model, IndexTranslateRuntime.Adapter, program, new()
        {
            ConversationId = conversationId,
            KvCacheLayout = new(6, 2, 256, program.CacheCapacity, KvCacheElementType.Float32)
        });
    }

    public InferenceSessionSnapshot Snapshot => _session.Snapshot;

    /// <summary>ExpectedRevision applies to the pre-reset snapshot. If admission fails after the reset,
    /// the sequence and revision have changed. Read Snapshot before retrying. An already cancelled
    /// token is rejected before reset, after Busy and ExpectedRevision validation.</summary>
    public InferenceTask<IndexTranslateTranslationResult> Submit(IndexTranslateTranslationRequest request,
        InferenceSubmissionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        options ??= new();
        lock (_gate)
        {
            var snapshot = _session.Snapshot;
            if (snapshot.Busy)
                throw new EngineException(EngineError.SessionBusy, "Session already has an admitted translation.", "session");
            if (options.ExpectedRevision is long expected && expected != snapshot.Revision)
                throw new EngineException(EngineError.StaleSessionRevision, "Stale translation session revision.", "session");
            cancellationToken.ThrowIfCancellationRequested();
            _session.ResetSession(_retainedKvBlocks);
            return _session.Submit(request, options with { ExpectedRevision = _session.Snapshot.Revision }, cancellationToken);
        }
    }

    public ValueTask DisposeAsync() { lock (_gate) return _session.DisposeAsync(); }
}

public static partial class IndexTranslateRuntime
{
    public static IndexTranslateTranslationInferenceSession CreateIndexTranslateTranslationSession(this InferenceRuntime runtime,
        LoadedModel model, IndexTranslateTranslationSessionOptions? options = null, string? conversationId = null)
        => new(runtime, model, new IndexTranslateTranslationProgram(model, options), conversationId);

    public static IndexTranslateTranslationSession CreateIndexTranslateTranslationSession(this LoadedModel model,
        IndexTranslateTranslationSessionOptions? options = null) => IndexTranslateTranslationSession.Create(model, options ?? new());
}
