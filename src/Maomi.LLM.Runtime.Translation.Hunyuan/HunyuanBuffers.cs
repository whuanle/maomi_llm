using System.Runtime.InteropServices;
using static Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

internal enum HunyuanHidden { Hidden, Normalized, Query, Attended }

/// <summary>All scratch expires at the fragment boundary.
/// 513 rows allow the internal full-prefix diagnostic after a 512-token prompt.
/// Only one layer's cached K/V is gathered, never a second 32-layer cache.</summary>
internal readonly ref struct HunyuanBuffers(Span<byte> arena)
{
    internal const int Rows = MaximumPromptTokens + 1, CacheRows = MaximumPromptTokens + MaximumNewTokens - 1;
    private const int Matrix = Rows * HiddenSize, SmallMatrix = Rows * KvHeads * HeadWidth;
    private const int Wide = Rows * FeedForwardSize, Cached = CacheRows * KvHeads * HeadWidth;
    private const int ProjectionTile = 64 * FeedForwardSize;
    // Only hidden and norm span both phases. Output projections write
    // the tail of the up matrix after attention or gate multiplication.
    private const int WideStart = 2 * Matrix, SmallStart = WideStart + 2 * Matrix;
    private const int CacheStart = SmallStart + 2 * SmallMatrix;
    private const int AttentionEnd = CacheStart + 2 * Cached, MlpEnd = WideStart + 2 * Wide;
    private const int TileStart = AttentionEnd > MlpEnd ? AttentionEnd : MlpEnd;
    internal const int Bytes = (TileStart + ProjectionTile) * sizeof(float);
    private readonly Span<float> _data = MemoryMarshal.Cast<byte, float>(arena);
    internal Span<float> Hidden(HunyuanHidden slot, int rows) => _data.Slice((int)slot * Matrix, rows * HiddenSize);
    internal Span<float> Projected(int rows) => _data.Slice(MlpEnd - Matrix, rows * HiddenSize);
    internal Span<float> Key(int rows) => _data.Slice(SmallStart, rows * KvHeads * HeadWidth);
    internal Span<float> Value(int rows) => _data.Slice(SmallStart + SmallMatrix, rows * KvHeads * HeadWidth);
    internal Span<float> FeedForward(int rows, bool up) => _data.Slice(WideStart + (up ? Wide : 0), rows * FeedForwardSize);
    internal Span<float> CachedKeys(int rows) => _data.Slice(CacheStart, rows * KvHeads * HeadWidth);
    internal Span<float> CachedValues(int rows) => _data.Slice(CacheStart + Cached, rows * KvHeads * HeadWidth);
    internal Span<float> Tile => _data.Slice(TileStart, ProjectionTile);
    internal Span<float> Logits => _data.Slice(WideStart, VocabularySize);
    // After the final norm only Norm is live. Reuse the expired query matrix.
    internal Span<float> BatchLogits(int count) => _data.Slice(WideStart, count * VocabularySize);
    // Attention scores expire before the next projection uses its tile.
    internal Span<float> Scores => Tile[..CacheRows];
}
