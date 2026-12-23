using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;
using static Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100Profile;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

/// <summary>Reusable Core inference session. Each admitted translation starts an independent sequence.</summary>
public sealed class M2M100TranslationInferenceSession : IAsyncDisposable
{
    private readonly int _retainedKvBlocks;
    private readonly object _gate = new();
    private readonly InferenceSession<M2M100TranslationRequest, M2M100TranslationResult> _session;

    internal M2M100TranslationInferenceSession(InferenceRuntime runtime, LoadedModel model,
        M2M100TranslationProgram program, string? conversationId)
    {
        _retainedKvBlocks = program.RetainedKvBlocks;
        var adapter = model.Descriptor.ValidatedProfile is M2M100Profile { UsesPackedAdapter: true }
            ? M2M100TranslationRuntime.PackedAdapter : M2M100TranslationRuntime.Adapter;
        _session = runtime.CreateSession(model, adapter, program, new()
        {
            ConversationId = conversationId,
            KvCacheLayout = new(program.DecoderLayers, AttentionHeads, HeadWidth, MaximumNewTokens, KvCacheElementType.Float32)
        });
    }

    public InferenceSessionSnapshot Snapshot => _session.Snapshot;

    /// <summary>ExpectedRevision applies to the pre-reset snapshot. If admission fails after the reset,
    /// the sequence and revision have changed. Read Snapshot before retrying.</summary>
    public InferenceTask<M2M100TranslationResult> Submit(M2M100TranslationRequest request,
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

public static partial class M2M100TranslationRuntime
{
    public static M2M100TranslationInferenceSession CreateM2M100TranslationSession(this InferenceRuntime runtime,
        LoadedModel model, M2M100TranslationSessionOptions? options = null, string? conversationId = null)
        => new(runtime, model, new M2M100TranslationProgram(model, options), conversationId);

    public static M2M100TranslationSession CreateM2M100TranslationSession(this LoadedModel model,
        M2M100TranslationSessionOptions? options = null) => M2M100TranslationSession.Create(model, options ?? new());
}
