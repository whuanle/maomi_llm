using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Models.Embedding.MiniLM;

internal static class MiniLmQ8
{
    // Four weight rows feed one projection tile. Even the 1536-wide FFN
    // needs only 24 KiB of transient weights, reused across all input tokens.
    internal static bool TryProject(CpuKernelDispatch cpu, ReadOnlySpan<byte> weights,
        ReadOnlySpan<float> input, Span<float> output, Span<float> scratch,
        int rows, int width, int columns, CancellationToken ct)
    {
        if (cpu.Mode != CpuKernelMode.Avx2 || !Avx2.IsSupported ||
            width is not (384 or 1536) || columns is not (384 or 1536)) return false;
        int panelBytes = 4 * width / 32 * 34;
        Span<float> panel = scratch[..(4 * width)];
        if (rows <= 0 || input.Length != (long)rows * width || output.Length != (long)rows * columns ||
            weights.Length != columns / 4 * panelBytes || weights.Overlaps(MemoryMarshal.AsBytes(panel)) ||
            weights.Overlaps(MemoryMarshal.AsBytes(output)) || panel.Overlaps(input) ||
            panel.Overlaps(output) || input.Overlaps(output))
            throw new ArgumentException("Invalid MiniLM Q8_0 projection storage.");

        for (int col = 0; col < columns; col += 4)
        {
            ct.ThrowIfCancellationRequested();
            DecodePanel(weights.Slice(col / 4 * panelBytes, panelBytes), panel);
            EmbeddingProjection.Project(cpu, panel, input, output, rows, width, columns, col, 4, ct, encoder: true);
        }
        return true;
    }

    internal static void DecodePanel(ReadOnlySpan<byte> weights, Span<float> panel)
    {
        if (panel.Length % 32 != 0 || weights.Length != panel.Length / 32 * 34L ||
            weights.Overlaps(MemoryMarshal.AsBytes(panel))) throw new ArgumentException("Invalid Q8 panel.");
        ref byte source = ref MemoryMarshal.GetReference(weights);
        ref float target = ref MemoryMarshal.GetReference(panel);
        // Each 34-byte block is exactly one Half scale and four groups of 8 signed codes.
        for (int i = 0, offset = 0; i < panel.Length; i += 32, offset += 34)
        {
            ref byte block = ref Unsafe.Add(ref source, offset);
            int bits = Unsafe.ReadUnaligned<ushort>(ref block);
            int magnitude = bits & 0x7fff;
            float scale = magnitude is >= 0x400 and < 0x7c00
                ? BitConverter.Int32BitsToSingle(((bits & 0x8000) << 16) | ((magnitude << 13) + 0x38000000))
                : (float)BitConverter.UInt16BitsToHalf((ushort)bits);
            var multiplier = Vector256.Create(scale);
            Expand(ref block, 2, multiplier).StoreUnsafe(ref target, (nuint)i);
            Expand(ref block, 10, multiplier).StoreUnsafe(ref target, (nuint)(i + 8));
            Expand(ref block, 18, multiplier).StoreUnsafe(ref target, (nuint)(i + 16));
            Expand(ref block, 26, multiplier).StoreUnsafe(ref target, (nuint)(i + 24));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Expand(ref byte block, nuint offset, Vector256<float> scale)
    {
        var codes = Vector64.LoadUnsafe(ref block, offset).AsSByte().ToVector128Unsafe();
        return scale * Avx.ConvertToVector256Single(Avx2.ConvertToVector256Int32(codes));
    }
}
