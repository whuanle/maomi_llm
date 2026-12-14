namespace Maomi.LLM.Runtime.BM25;

/// <summary>Scoring, chunking and input limits for a model-free lexical index.</summary>
public sealed record Bm25Options
{
    public double K1 { get; init; } = 1.2;
    public double B { get; init; } = 0.75;
    public int ChunkSize { get; init; } = 1000;
    public int ChunkOverlap { get; init; } = 100;
    public int MaxDocumentChars { get; init; } = 1_000_000;
    public int MaxTotalChars { get; init; } = 16_000_000;
    public int MaxDocuments { get; init; } = 10_000;
    public int MaxChunks { get; init; } = 50_000;
    public int MaxQueryChars { get; init; } = 4096;
    public int MaxResults { get; init; } = 100;

    internal void Validate()
    {
        if (!double.IsFinite(K1) || K1 <= 0 || K1 > 100 || !double.IsFinite(B) || B < 0 || B > 1)
            throw new ArgumentOutOfRangeException(nameof(K1), "Require finite 0 < K1 <= 100 and 0 <= B <= 1.");
        if (ChunkSize is < 2 or > 65536 || ChunkOverlap < 0 || ChunkOverlap >= ChunkSize - 1)
            throw new ArgumentOutOfRangeException(nameof(ChunkSize), "Require 2 <= chunk size <= 65536 and 0 <= overlap < size - 1.");
        if (MaxDocumentChars <= 0 || MaxTotalChars <= 0 || MaxDocuments <= 0 || MaxChunks <= 0 || MaxQueryChars <= 0 || MaxResults <= 0)
            throw new ArgumentOutOfRangeException(nameof(MaxDocumentChars), "All resource limits must be positive.");
        if (MaxDocumentChars > int.MaxValue / 4)
            throw new ArgumentOutOfRangeException(nameof(MaxDocumentChars), "Document UTF-8 byte lengths must fit a signed 32-bit snapshot field.");
    }
}
