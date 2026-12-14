using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

/// <summary>Owns a private immutable copy of tightly packed pixel rows. No caller memory is retained.</summary>
/// <remarks>Creation is a synchronous caller-owned allocation, before Core task admission. Retaining this
/// object after Completion remains the caller's responsibility. Core accounts its full storage per admitted task.</remarks>
public sealed class PpOcrV4ImageSnapshot
{
    private readonly byte[] _pixels;
    private PpOcrV4ImageSnapshot(byte[] pixels, int width, int height, ImagePixelFormat format)
    { _pixels = pixels; Width = width; Height = height; Format = format; }

    public int Width { get; }
    public int Height { get; }
    public ImagePixelFormat Format { get; }
    public int PixelBytes => _pixels.Length;
    /// <summary>Pixel payload plus conservative snapshot and array headers charged by Core.</summary>
    public long RetainedBytes => (long)_pixels.Length + 128;

    /// <summary>Validates dimensions, stride, effective extent, profile aspect and packed-byte limit before allocating.
    /// Copies pixels only, excluding every row's padding and any trailing backing memory.</summary>
    /// <remarks>The source must stay valid and unchanged until this method returns. Afterwards it may be modified,
    /// disposed or returned to its pool. ReadOnlyMemory alone is not an immutability guarantee.</remarks>
    public static PpOcrV4ImageSnapshot CopyFrom(in ImageView image, int maxPixelBytes = 16 * 1024 * 1024,
        CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(maxPixelBytes);
        _ = ImagePreprocessor.RecognitionWidth(in image);
        byte[] pixels = image.CopyPackedPixels(maxPixelBytes, cancellationToken);
        return new(pixels, image.Width, image.Height, image.Format);
    }

    internal ImageView View => new(_pixels, Width, Height, checked(Width * (int)Format), Format);
}
