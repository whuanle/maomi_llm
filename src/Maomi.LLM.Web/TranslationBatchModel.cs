using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.Plamo;

namespace Maomi.LLM.Web;

// A model lease covers all sessions. Only the dispatcher may issue work on them.
internal sealed class TranslationBatchModel : IAsyncDisposable
{
    private readonly LoadedModel _model;
    private readonly InferenceRuntime _runtime;
    private readonly IAsyncDisposable _session;
    private readonly IAsyncDisposable? _batch;
    internal IndexTranslateContinuousSession? Continuous => _session as IndexTranslateContinuousSession;

    private TranslationBatchModel(LoadedModel model, InferenceRuntime runtime, IAsyncDisposable session, IAsyncDisposable? batch)
        => (_model, _runtime, _session, _batch) = (model, runtime, session, batch);

    internal static TranslationBatchModel Load(string path, ModelAdapter adapter, CancellationToken ct, int continuousSize = 0)
    {
        var loader = new ModelLoader(new() { MaxControlledBytes = 8L << 30, MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount) },
            adapters: new(adapter));
        LoadedModel? model = null;
        InferenceRuntime? runtime = null;
        try
        {
            model = loader.Load(path, ct);
            runtime = model.CreateInferenceRuntime(new()
            {
                WorkerCount = 1, MaxSessions = 2, MaxOperationStateBytes = 112L << 20, MaxTerminalRecords = 2
            });
            if (adapter == PlamoTranslationRuntime.Adapter)
                return new(model, runtime, runtime.CreatePlamoTranslationSession(model), runtime.CreatePlamoTranslationBatchSession(model));
            if (adapter == HunyuanTranslationRuntime.Adapter)
                return new(model, runtime, runtime.CreateHunyuanTranslationSession(model), runtime.CreateHunyuanTranslationBatchSession(model));
            if (continuousSize > 1)
                return new(model, runtime, runtime.CreateIndexTranslateContinuousSession(model, continuousSize), null);
            return new(model, runtime, runtime.CreateIndexTranslateTranslationSession(model), runtime.CreateIndexTranslateTranslationBatchSession(model));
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

    internal int Count(TranslateRequest r, CancellationToken ct) => _session switch
    {
        PlamoTranslationInferenceSession => _model.CountPlamoInputTokens(new(r.Input, r.Source, r.Target), ct),
        HunyuanTranslationInferenceSession => _model.CountHunyuanInputTokens(new(r.Input, r.Source, r.Target), ct),
        IndexTranslateTranslationInferenceSession => _model.CountIndexTranslateInputTokens(new(r.Input, r.Source, r.Target), ct),
        _ => throw new InvalidOperationException()
    };

    internal async Task<IResult[]> Translate(TranslateRequest[] rows, CancellationToken ct)
    {
        var first = rows[0];
        if (rows.Length == 1)
        {
            object result = _session switch
            {
                PlamoTranslationInferenceSession s => await Complete(s.Submit(new(first.Input, first.Source, first.Target), cancellationToken: ct), ct),
                HunyuanTranslationInferenceSession s => await Complete(s.Submit(new(first.Input, first.Source, first.Target), cancellationToken: ct), ct),
                IndexTranslateTranslationInferenceSession s => await Complete(s.Submit(new(first.Input, first.Source, first.Target), cancellationToken: ct), ct),
                _ => throw new InvalidOperationException()
            };
            return [Text(result)];
        }
        return _batch switch
        {
            PlamoTranslationBatchSession batch => (await Complete(batch.Submit(
                rows.Select(r => new PlamoTranslationRequest(r.Input, r.Source, r.Target)).ToArray(), cancellationToken: ct), ct)).Select(Text).ToArray(),
            HunyuanTranslationBatchSession batch => (await Complete(batch.Submit(
                rows.Select(r => new HunyuanTranslationRequest(r.Input, r.Source, r.Target)).ToArray(), cancellationToken: ct), ct)).Select(Text).ToArray(),
            IndexTranslateTranslationBatchSession batch => (await Complete(batch.Submit(
                rows.Select(r => new IndexTranslateTranslationRequest(r.Input, r.Source, r.Target)).ToArray(), cancellationToken: ct), ct)).Select(Text).ToArray(),
            _ => throw new InvalidOperationException()
        };
    }

    private static IResult Text(object result) => result switch
    {
        PlamoTranslationResult p => Response(p.Text, p.ReachedTokenLimit),
        HunyuanTranslationResult h => Response(h.Text, h.ReachedTokenLimit),
        IndexTranslateTranslationResult i => Response(i.Text, i.ReachedTokenLimit),
        _ => throw new InvalidOperationException()
    };

    internal static IResult Response(string text, bool limit) =>
        limit || string.IsNullOrWhiteSpace(text)
            ? Results.UnprocessableEntity(new ApiError(limit ? "翻译达到生成上限，请分句重试。" : "翻译结果为空。"))
            : Results.Ok(new TextResult(text));

    internal static async Task<T> Complete<T>(InferenceTask<T> task, CancellationToken ct)
    {
        var result = await task.Completion.ConfigureAwait(false);
        ct.ThrowIfCancellationRequested();
        if (result.Status != InferenceTaskStatus.Completed || result.Output is null)
            throw InferenceCompatibility.CreateException(result.Error);
        return result.Output;
    }

    public async ValueTask DisposeAsync()
    {
        // The runtime drains and closes all sessions, including outstanding operations.
        try { await _runtime.DisposeAsync(); }
        finally
        {
            try { _model.Dispose(); }
            finally { _model.CpuScheduler.Dispose(); }
        }
    }
}
