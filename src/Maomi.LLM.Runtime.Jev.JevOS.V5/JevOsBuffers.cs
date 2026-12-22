using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal static class JevOsBuffers
{
    private static readonly int[] Widths = [1536, 1536, 2048, 256, 256, 2048, 256, 256, 2048, 2048, 1536, 4608];
    internal const int TileRows = 4, TileFloats = TileRows * JevOsProfile.FeedForward;
    // Hidden stays live. Q/K/V are dead before attention output; the permuted
    // heads are dead before merging. The MLP gate then reuses attention storage.
    private static readonly int[] Offsets = [0, 1536, 3072, 5120, 5376, 5632, 7680, 7936, 3072, 5632, 1536, 3072];
    // KV heads occupy [7680,8192) during attention.
    private const int Width = 8192;
    internal const int Bytes = (JevOsRuntime.MaximumPromptTokens * (Width + 1) + TileFloats) * sizeof(float);
    internal static int BytesFor(int rows) => checked((rows * (Width + 1) + TileFloats) * sizeof(float));
    internal static Span<float> At(Span<byte> bytes, int slot, int capacity, int rows)
    {
        if ((uint)rows > (uint)capacity) throw new ArgumentOutOfRangeException(nameof(rows));
        return MemoryMarshal.Cast<byte, float>(bytes).Slice(capacity * Offsets[slot], rows * Widths[slot]);
    }
    // Give both the activations and the weight tile a common 32-byte boundary.
    // Attention uses the tile as its score buffer between projections.
    internal static unsafe Span<byte> Align(Span<byte> bytes, int rows)
    {
        int padding;
        fixed (byte* start = bytes) padding = (int)(-(nint)start & 31);
        int size = (rows * Width + TileFloats) * sizeof(float);
        return bytes.Slice(padding <= bytes.Length - size ? padding : 0, size);
    }
    internal static Span<float> Scores(Span<byte> bytes, int rows) => WeightTile(bytes)[..rows];
    internal static Span<float> WeightTile(Span<byte> bytes) => MemoryMarshal.Cast<byte, float>(bytes)[^TileFloats..];
}
