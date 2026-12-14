namespace Maomi.LLM.Runtime.Models.Embedding;

/// <summary>A synchronous embedding session returning caller-owned results.</summary>
public interface IEmbeddingSession : IDisposable
{
    EmbeddingResult Run(string input, CancellationToken cancellationToken = default);
}
