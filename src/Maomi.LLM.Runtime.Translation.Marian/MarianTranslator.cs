namespace Maomi.LLM.Runtime.Models.Translation.Marian;

public sealed class MarianTranslator
    : IDisposable
{
    private readonly ModelHandle<MarianTranslationSession> _handle;

    internal MarianTranslator(ModelHandle<MarianTranslationSession> handle) => _handle = handle;

    public string Translate(string text, CancellationToken cancellationToken = default)
        => _handle.Session.Run(text, cancellationToken).Text;

    public void Dispose() => _handle.Dispose();
}
