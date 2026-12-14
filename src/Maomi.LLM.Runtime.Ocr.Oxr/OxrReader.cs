using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Ocr.Oxr;

/// <summary>Recognizes one independent image per request. The image is copied before the call returns.</summary>
public sealed class OxrReader : IAsyncDisposable
{
    private readonly LoadedModel _model;
    private readonly InferenceRuntime _runtime;

    internal OxrReader(string path, CancellationToken token)
    {
        var loader = new ModelLoader(new() { MaxControlledBytes = 8L << 30, MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount) },
            adapters: new(OxrRuntime.Adapter));
        try
        {
            _model = loader.Load(path, token);
            _runtime = _model.CreateInferenceRuntime(new()
            {
                WorkerCount = 1, MaxSessions = 1,
                MaxWorkspaceBytes = OxrRuntime.WorkspaceBytes(),
                MaxOperationStateBytes = OxrRuntime.OperationStateBytes()
            });
        }
        catch
        {
            try { _model?.Dispose(); }
            finally { loader.CpuScheduler.Dispose(); }
            throw;
        }
    }

    public Task<OxrDocumentResult> RecognizeAsync(ImageView image, OxrTask task = OxrTask.WholePage,
        int maxNewTokens = 128, CancellationToken cancellationToken = default)
        => RunAsync(OxrRequest.CopyFrom(in image, task, maxNewTokens, cancellationToken: cancellationToken), cancellationToken);

    private async Task<OxrDocumentResult> RunAsync(OxrRequest request, CancellationToken token)
    {
        await using var session = _runtime.CreateOxrSession(_model);
        var done = await session.Submit(request, cancellationToken: token).Completion.ConfigureAwait(false);
        if (done.Status == InferenceTaskStatus.Completed) return done.Output!;
        if (done.Status == InferenceTaskStatus.Cancelled) throw new OperationCanceledException(token);
        if (done.Error?.Code is { } code) throw new EngineException(code, done.Error.Message, "ocr");
        throw new InvalidOperationException(done.Error?.Message ?? $"OCR failed: {done.Status}");
    }

    public async ValueTask DisposeAsync()
    {
        try { await _runtime.DisposeAsync().ConfigureAwait(false); }
        finally
        {
            try { _model.Dispose(); }
            finally { _model.CpuScheduler.Dispose(); }
        }
    }
}
