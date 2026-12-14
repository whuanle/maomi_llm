using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;
using static Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

/// <summary>Reusable Core inference session. Each admitted translation starts an independent sequence.</summary>
public sealed class PlamoTranslationInferenceSession : IAsyncDisposable
{
    private readonly int _retainedKvBlocks;
    private readonly object _gate = new();
    private readonly InferenceSession<PlamoTranslationRequest, PlamoTranslationResult> _session;

    internal PlamoTranslationInferenceSession(InferenceRuntime runtime, LoadedModel model,
        PlamoTranslationProgram program, string? conversationId)
    {
        _retainedKvBlocks = program.RetainedKvBlocks;
        _session = runtime.CreateSession(model, PlamoTranslationRuntime.Adapter, program, new()
        {
            ConversationId = conversationId,
            KvCacheLayout = new(Layers, KvHeads, HeadWidth, program.CacheCapacity, KvCacheElementType.Float32)
        });
    }

    public InferenceSessionSnapshot Snapshot => _session.Snapshot;

    /// <summary>ExpectedRevision applies to the pre-reset snapshot. If admission fails after the reset,
    /// the sequence and revision have changed. Read Snapshot before retrying.</summary>
    public InferenceTask<PlamoTranslationResult> Submit(PlamoTranslationRequest request,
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
            _session.ResetSession(_retainedKvBlocks);
            return _session.Submit(request, options with { ExpectedRevision = _session.Snapshot.Revision }, cancellationToken);
        }
    }

    public ValueTask DisposeAsync() { lock (_gate) return _session.DisposeAsync(); }
}

public static partial class PlamoTranslationRuntime
{
    public static PlamoTranslationInferenceSession CreatePlamoTranslationSession(this InferenceRuntime runtime,
        LoadedModel model, PlamoTranslationSessionOptions? options = null, string? conversationId = null)
        => new(runtime, model, new PlamoTranslationProgram(model, options), conversationId);

    public static PlamoTranslationSession CreatePlamoTranslationSession(this LoadedModel model,
        PlamoTranslationSessionOptions? options = null) => PlamoTranslationSession.Create(model, options ?? new());
}


