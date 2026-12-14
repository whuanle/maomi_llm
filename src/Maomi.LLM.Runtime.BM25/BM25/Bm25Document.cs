namespace Maomi.LLM.Runtime.BM25;

/// <summary>Plain source text. IDs are ordinal, case-sensitive and unique within an index.</summary>
public sealed record Bm25Document(string Id, string Text, string? Source = null);

/// <summary>An owned hit snapshot. Offsets refer to UTF-16 positions in the original source text.</summary>
public sealed record Bm25SearchResult(
    string DocumentId, string? Source, int ChunkIndex, int Start, int Length, string Text, double Score);
