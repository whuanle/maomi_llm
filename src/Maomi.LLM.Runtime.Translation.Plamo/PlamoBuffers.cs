using System.Runtime.InteropServices;
using static Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

/// <summary>All activations, projection tiles and one gathered cache layer belong to Core scratch.
/// The 513th row is solely for a diagnostic full prefix; production prefill is at most 512.</summary>
internal readonly ref struct PlamoBuffers(Span<byte> arena)
{
    internal const int Rows = MaximumPromptTokens + 1, CacheRows = MaximumPromptTokens + MaximumNewTokens - 1;
    internal const int QueryWidth = QueryHeads * HeadWidth, QkvWidth = QueryWidth + 2 * HeadWidth;
    private const int Matrix = Rows * HiddenSize, QueryMatrix = Rows * QueryWidth, Small = Rows * HeadWidth;
    private const int QueryStart = 2 * Matrix, FusedStart = QueryStart + 2 * QueryMatrix;
    // Attention scratch is dead after post-mixer normalization. The MLP
    // overwrites it, including the gathered (rotated) copy of the KV cache.
    private const int SmallStart = FusedStart + Rows * QkvWidth, GateStart = QueryStart;
    private const int CacheStart = SmallStart + 2 * Small, Cached = CacheRows * HeadWidth;
    private const int AttentionEnd = CacheStart + 2 * Cached, MlpEnd = GateStart + Rows * 2 * FeedForwardSize;
    private const int TileStart = AttentionEnd > MlpEnd ? AttentionEnd : MlpEnd, TileSize = 64 * FeedForwardSize;
    internal const int Bytes = (TileStart + TileSize) * sizeof(float);
    private readonly Span<float> _data = MemoryMarshal.Cast<byte, float>(arena);
    internal Span<float> Hidden(int rows) => _data[..(rows * HiddenSize)];
    internal Span<float> Norm(int rows) => _data.Slice(Matrix, rows * HiddenSize);
    // The tail is beyond the largest attended and compacted gate product.
    internal Span<float> Projected(int rows) => _data.Slice(MlpEnd - Matrix, rows * HiddenSize);
    internal Span<float> Query(int rows) => _data.Slice(QueryStart, rows * QueryWidth);
    internal Span<float> Attended(int rows) => _data.Slice(QueryStart + QueryMatrix, rows * QueryWidth);
    internal Span<float> Qkv(int rows) => _data.Slice(FusedStart, rows * QkvWidth);
    internal Span<float> Key(int rows) => _data.Slice(SmallStart, rows * HeadWidth);
    internal Span<float> Value(int rows) => _data.Slice(SmallStart + Small, rows * HeadWidth);
    internal Span<float> GateUp(int rows) => _data.Slice(GateStart, rows * 2 * FeedForwardSize);
    internal Span<float> CachedKeys(int rows) => _data.Slice(CacheStart, rows * HeadWidth);
    internal Span<float> CachedValues(int rows) => _data.Slice(CacheStart + Cached, rows * HeadWidth);
    internal Span<float> Tile => _data.Slice(TileStart, TileSize);
    internal Span<float> Logits => _data.Slice(GateStart, VocabularySize);
    internal Span<float> BatchLogits(int count) => _data.Slice(GateStart, count * VocabularySize);
    // Attention scores expire before the next projection uses its tile.
    internal Span<float> Scores => Tile[..CacheRows];
}
