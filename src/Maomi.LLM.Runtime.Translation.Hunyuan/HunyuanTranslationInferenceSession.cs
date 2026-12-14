using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;
using static Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

/// <summary>Reusable Core inference session. Each admitted translation starts an independent sequence.</summary>
public sealed class HunyuanTranslationInferenceSession : IAsyncDisposable
{
    private readonly object _gate = new();
    private readonly int _retainedKvBlocks;
    private readonly InferenceSession<HunyuanTranslationRequest, HunyuanTranslationResult> _session;

    internal HunyuanTranslationInferenceSession(InferenceRuntime runtime, LoadedModel model,
        HunyuanTranslationProgram program, string? conversationId)
    {
        _retainedKvBlocks = program.RetainedKvBlocks;
        _session = runtime.CreateSession(model, HunyuanTranslationRuntime.Adapter, program, new()
        {
            ConversationId = conversationId,
            KvCacheLayout = new(Layers, KvHeads, HeadWidth, program.CacheCapacity, KvCacheElementType.Float32)
        });
    }

    public InferenceSessionSnapshot Snapshot => _session.Snapshot;

    /// <summary>ExpectedRevision applies to the pre-reset snapshot. If admission fails after the reset,
    /// the sequence and revision have changed. Read Snapshot before retrying.</summary>
    public InferenceTask<HunyuanTranslationResult> Submit(HunyuanTranslationRequest request,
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

public static partial class HunyuanTranslationRuntime
{
    public static HunyuanTranslationInferenceSession CreateHunyuanTranslationSession(this InferenceRuntime runtime,
        LoadedModel model, HunyuanTranslationSessionOptions? options = null, string? conversationId = null)
        => new(runtime, model, new HunyuanTranslationProgram(model, options), conversationId);

    public static HunyuanTranslationSession CreateHunyuanTranslationSession(this LoadedModel model,
        HunyuanTranslationSessionOptions? options = null) => HunyuanTranslationSession.Create(model, options ?? new());
}

