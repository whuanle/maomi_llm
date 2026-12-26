using System.Runtime.InteropServices;
using static Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100Profile;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

// The order within a step is projection, split, attention, merge, residual.
// Token-major K/V expire after the split. Query expires before output projection.
internal enum HiddenBuffer
{
    Hidden, Normalized, Projected, Key, Value, HeadKey, HeadValue,
    Query = Projected, HeadQuery = Key, Attended = Value, Merged = HeadKey
}

/// <summary>Only cross-attention K/V survive the encoder step.</summary>
internal readonly ref struct M2M100Buffers
{
    internal const int Bytes = 2 * MaximumSourceTokens * HiddenSize * sizeof(float);
    private readonly Span<float> _states, _scratch;
    private readonly int _stateSize, _matrix;

    // Hidden and normalized states stay in Core. Before any cross K/V is
    // written, even SMALL-100 has six free source matrices for five temporaries.
    internal M2M100Buffers(Span<byte> arena, Span<float> cross, int sourceCount)
    {
        _stateSize = _matrix = sourceCount * HiddenSize;
        _states = MemoryMarshal.Cast<byte, float>(arena)[..(2 * _stateSize)];
        _scratch = cross[..(5 * _matrix)];
    }

    // A decoder group holds up to three independent hidden states. Five
    // 160-row matrices still fit in the remaining arena.
    internal M2M100Buffers(Span<byte> arena)
    {
        _stateSize = DecoderBatch.Capacity * HiddenSize;
        _matrix = MaximumNewTokens * HiddenSize;
        var data = MemoryMarshal.Cast<byte, float>(arena);
        _states = data[..(2 * _stateSize)];
        _scratch = data[(2 * _stateSize)..];
    }

    internal Span<float> Hidden(HiddenBuffer slot, int rows) =>
        slot < HiddenBuffer.Projected
            ? _states.Slice((int)slot * _stateSize, rows * HiddenSize)
            : _scratch.Slice((slot - HiddenBuffer.Projected) * _matrix, rows * HiddenSize);

    // The four K/V regions are free during the FFN. The decoder can reuse
    // all temporaries for vocabulary projection and token-major cross traces.
    internal Span<float> FeedForward(int rows) => _scratch.Slice(_matrix, rows * FeedForwardSize);
    // One query and one attention result per request occupy disjoint rows
    // in the first matrix. Keys and values still own the other four matrices.
    internal Span<float> DecoderResults(int rows) =>
        _scratch.Slice(DecoderBatch.Capacity * HiddenSize, rows * HiddenSize);

    internal Span<float> Logits => _scratch[..VocabularySize];
}
