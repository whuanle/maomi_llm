using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding.JevEmbed;

// One admitted arena; all buffers reserve the closed profile's maximum 1024-token extent.
internal sealed class JevEmbedBuffers
{
    internal enum Slot { Hidden, Norm, Projected, Q, K, V, QHeads, KHeads, VHeads, Attention, Merged, Gate, Scores, Tokens, Pooled }
    private readonly int[] _offsets = new int[(int)Slot.Pooled + 1];
    internal int CapacityBytes { get; }
    internal int Int8Offset { get; }
    internal JevEmbedBuffers(JevEmbedSpec s, bool int8 = false)
    {
        const int t = JevEmbedSpec.MaxTokens;
        int h = t * s.Hidden, q = t * s.QueryWidth, kv = t * s.KvWidth, f = t * s.Intermediate;
        static BufferLifetime Buffer(Slot slot, int elements, int first, int last)
            => new(slot.ToString(), checked(elements * sizeof(float)), 64, first, last);
        // Both Qwen variants keep their head-major query/key alive through attention,
        // but after the merge their storage is free for the much wider MLP.
        var plan = BufferLifetimePlanner.Plan(
            ["tokenize", "lookup", "qkv", "split", "attention", "merge", "project", "gate", "silu", "down", "pool"],
            [
                Buffer(Slot.Hidden, h, 1, 10), Buffer(Slot.Norm, h, 2, 10), Buffer(Slot.Projected, h, 6, 9),
                // Later segments still read V while earlier segments write attention.
                Buffer(Slot.Q, q, 2, 4), Buffer(Slot.K, kv, 2, 4), Buffer(Slot.V, kv, 2, 4),
                Buffer(Slot.QHeads, q, 3, 4), Buffer(Slot.KHeads, kv, 3, 4), Buffer(Slot.VHeads, kv, 3, 4),
                Buffer(Slot.Attention, q, 4, 5), Buffer(Slot.Merged, q, 5, 6),
                Buffer(Slot.Gate, f, 7, 9),
                Buffer(Slot.Scores, t, 4, 4), Buffer(Slot.Tokens, t, 0, 1), Buffer(Slot.Pooled, s.Hidden, 10, 10)
            ]);
        for (int i = 0; i < _offsets.Length; i++) _offsets[i] = plan.Buffers[i].Offset;
        Int8Offset = checked((plan.PeakWorkspaceBytes + 63) & ~63);
        CapacityBytes = int8
            ? checked(Int8Offset + f / JevInt8Projection.Group * JevInt8Projection.Activation)
            : plan.PeakWorkspaceBytes;
    }
    internal Span<float> Float(Span<byte> arena, Slot slot, int count) => MemoryMarshal.Cast<byte,float>(arena.Slice(_offsets[(int)slot],checked(count*4)));
    internal Span<int> Tokens(Span<byte> arena) => MemoryMarshal.Cast<byte,int>(arena.Slice(_offsets[(int)Slot.Tokens], JevEmbedSpec.MaxTokens*4));
}
