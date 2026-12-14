namespace Maomi.LLM.Runtime.State;

public enum KvCacheElementType { Float32, Float16, BFloat16 }

/// <summary>Immutable token-major KV geometry. KV heads may differ from attention query heads (GQA).</summary>
public sealed class KvCacheLayout
{
    public KvCacheLayout(int layers, int kvHeads, int headDimension, int maxTokens,
        KvCacheElementType elementType, int blockTokens = 16)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(layers);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(kvHeads);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(headDimension);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxTokens);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockTokens);
        ElementSizeBytes = elementType switch
        {
            KvCacheElementType.Float32 => 4,
            KvCacheElementType.Float16 or KvCacheElementType.BFloat16 => 2,
            _ => throw new ArgumentOutOfRangeException(nameof(elementType))
        };
        Layers = layers; KvHeads = kvHeads; HeadDimension = headDimension; MaxTokens = maxTokens;
        ElementType = elementType; BlockTokens = blockTokens;
        BytesPerLayerToken = checked((long)kvHeads * headDimension * ElementSizeBytes);
        BytesPerToken = checked(BytesPerLayerToken * layers * 2);
    }

    public int Layers { get; }
    public int KvHeads { get; }
    public int HeadDimension { get; }
    public int MaxTokens { get; }
    public KvCacheElementType ElementType { get; }
    public int BlockTokens { get; }
    public int ElementSizeBytes { get; }
    /// <summary>One token in one layer, for either K or V alone.</summary>
    public long BytesPerLayerToken { get; }
    /// <summary>One token across every layer, including both K and V.</summary>
    public long BytesPerToken { get; }
}
