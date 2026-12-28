using System.Collections.Concurrent;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

namespace Maomi.LLM.Web;

// The dispatcher grants at most one lease per session. All sessions share the
// model, packed projections and CPU scheduler, and keep their own decoder state.
internal sealed class SmallTranslationModel : IAsyncDisposable
{
    private readonly LoadedModel _model;
    private readonly InferenceRuntime _runtime;
    private readonly ConcurrentStack<M2M100TranslationInferenceSession> _available = new();

    private SmallTranslationModel(LoadedModel model, InferenceRuntime runtime)
        => (_model, _runtime) = (model, runtime);

    internal static SmallTranslationModel Load(string path, CancellationToken ct)
    {
        int workers = Math.Min(4, Environment.ProcessorCount);
        var loader = new ModelLoader(new() { MaxControlledBytes = 4L << 30, EnableModelReadAhead = true, MaxCpuConcurrency = workers },
            adapters: new(M2M100TranslationRuntime.FilteredAdapter));
        LoadedModel? model = null;
        InferenceRuntime? runtime = null;
        try
        {
            model = loader.Load(path, ct);
            var program = new M2M100TranslationProgram(model);
            runtime = model.CreateInferenceRuntime(new()
            {
                WorkerCount = workers, MaxSessions = workers, MaxTerminalRecords = workers,
                MaxWorkspaceBytes = program.WorkspaceBytes, MaxOperationStateBytes = program.OperationStateBytes
            });
            var owner = new SmallTranslationModel(model, runtime);
            for (int i = 0; i < workers; i++)
            {
                ct.ThrowIfCancellationRequested();
                owner._available.Push(runtime.CreateM2M100TranslationSession(model));
            }
            return owner;
        }
        catch
        {
            try { runtime?.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
            finally
            {
                try { model?.Dispose(); }
                finally { loader.CpuScheduler.Dispose(); }
            }
            throw;
        }
    }

    internal async Task<IResult> Translate(TranslateRequest request, CancellationToken ct)
    {
        if (!_available.TryPop(out var session))
            throw new InvalidOperationException("Missing SMALL-100 session for an admitted request.");
        try
        {
            var task = session.Submit(new(request.Input, request.Source, request.Target), cancellationToken: ct);
            var result = await TranslationBatchModel.Complete(task, ct);
            return TranslationBatchModel.Response(result.Text, result.ReachedTokenLimit);
        }
        finally { _available.Push(session); }
    }

    public async ValueTask DisposeAsync()
    {
        try { await _runtime.DisposeAsync(); }
        finally
        {
            try { _model.Dispose(); }
            finally { _model.CpuScheduler.Dispose(); }
        }
    }
}
