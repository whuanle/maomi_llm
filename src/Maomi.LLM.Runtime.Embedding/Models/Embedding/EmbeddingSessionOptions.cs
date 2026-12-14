namespace Maomi.LLM.Runtime.Models.Embedding;
public sealed record EmbeddingSessionOptions
{
    public bool RejectTruncation { get; init; }
}
