using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;

namespace Maomi.LLM.Runtime.Models.Translation.Marian;

/// <summary>A reusable Core session whose every submission starts an independent source sequence.</summary>
public sealed class MarianTranslationInferenceSession : IAsyncDisposable
{
    private readonly int _retainedKvBlocks;
    private readonly object _gate = new();
    private readonly InferenceSession<string, MarianTranslationResult> _session;
    internal MarianTranslationInferenceSession(InferenceRuntime runtime, LoadedModel model, MarianTranslationProgram program, string? conversationId)
    {
        _retainedKvBlocks = program.RetainedKvBlocks;
        _session = runtime.CreateSession(model, MarianTranslationRuntime.Adapter, program,
            new() { ConversationId = conversationId, KvCacheLayout = new(6, 8, 64, 160, KvCacheElementType.Float32) });
    }
    public InferenceSessionSnapshot Snapshot => _session.Snapshot;
    /// <summary>Checks the caller's pre-reset revision, then atomically resets and submits through this facade.
    /// A rejected admission after Reset still changes revision/sequence; re-read Snapshot before retry.</summary>
    public InferenceTask<MarianTranslationResult> Submit(string source, InferenceSubmissionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(source); options ??= new();
        lock (_gate)
        {
            var snapshot = _session.Snapshot;
            if (snapshot.Busy) throw new EngineException(EngineError.SessionBusy, "Session already has an admitted translation.", "session");
            if (options.ExpectedRevision is { } expected && expected != snapshot.Revision)
                throw new EngineException(EngineError.StaleSessionRevision, "Stale translation session revision.", "session");
            _session.ResetSession(_retainedKvBlocks);
            return _session.Submit(source, options with { ExpectedRevision = _session.Snapshot.Revision }, cancellationToken);
        }
    }
    public ValueTask DisposeAsync() { lock (_gate) return _session.DisposeAsync(); }
}
