using Maomi.LLM.Runtime.Extensibility;

namespace Maomi.LLM.Runtime;

/// <summary>Owns a private scheduler, model and reusable session for a convenience API.</summary>
public sealed class ModelHandle<TSession> : IDisposable where TSession : class, IDisposable
{
    private readonly LoadedModel _model;
    private int _disposed;
    public TSession Session { get; }

    private ModelHandle(LoadedModel model, TSession session)
    {
        _model = model;
        Session = session;
    }

    public static ModelHandle<TSession> Load(string path, EngineOptions options, ModelAdapterRegistry adapters,
        Func<LoadedModel, TSession> createSession, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(createSession);
        var loader = new ModelLoader(options, adapters: adapters);
        LoadedModel? model = null;
        try
        {
            model = loader.Load(path, cancellationToken);
            return new(model, createSession(model) ?? throw new InvalidOperationException("Session factory returned null."));
        }
        catch
        {
            try { model?.Dispose(); }
            finally { loader.CpuScheduler.Dispose(); }
            throw;
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        try { Session.Dispose(); }
        finally
        {
            try { _model.Dispose(); }
            finally { _model.CpuScheduler.Dispose(); }
        }
    }
}
