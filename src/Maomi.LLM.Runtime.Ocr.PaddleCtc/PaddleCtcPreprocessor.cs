using System.Runtime.InteropServices;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

/// <summary>Fixed-width recognition input shared by Paddle CTC and tensor-based callers.</summary>
public static class PaddleCtcPreprocessor
{
    /// <summary>Resize an RGB24 or Gray8 line to height 48, normalize in BGR order and pad to
    /// width 320. The input tensor holds 3 × 48 × 320 floats in CHW order. A reusable scratch
    /// buffer of 3 × 48 × 320 bytes covers all supported widths. Buffers must not overlap.</summary>
    public static void Prepare48x320(in ImageView image, Span<byte> scratch, Span<float> input,
        CancellationToken cancellationToken = default)
    {
        var destination = MemoryMarshal.AsBytes(input);
        if (image.Pixels.Overlaps(scratch) || image.Pixels.Overlaps(destination) || scratch.Overlaps(destination))
            throw new ArgumentException("Recognition buffers must be distinct.");
        ImagePreprocessor.Recognition(in image, scratch, input, cancellationToken);
    }
}
