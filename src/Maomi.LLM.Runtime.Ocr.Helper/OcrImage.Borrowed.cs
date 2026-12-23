using Maomi.LLM.Image;

namespace Maomi.LLM.Runtime.Models.Ocr;

public sealed partial class OcrImage
{
    /// <summary>
    /// Decode tightly packed RGB24 into caller-owned memory. The returned image,
    /// its crops, and their pixel views borrow only the written prefix.
    /// </summary>
    /// <remarks>
    /// Reserve three bytes per pixel. A 16 MiB buffer covers all supported images.
    /// Encoded bytes and destination must not overlap. Do not modify, dispose, reuse
    /// or return the destination to a pool until every reader has finished, including
    /// asynchronous work on crops. Discard the destination contents on failure.
    /// Use Load when the resulting image must retain independent storage.
    /// </remarks>
    public static OcrImage LoadInto(ReadOnlySpan<byte> encodedImage, Memory<byte> destination,
        CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var image = SkiaImageDecoder.DecodeInto(encodedImage, destination.Span,
            Maomi.LLM.Image.ImagePixelFormat.Rgb24, CreateDecodeOptions(), cancellationToken);
        // Keep even AsView().Pixels and nested crops inside this decode. The
        // unused portion can contain pixels of an earlier, larger document.
        return new OcrImage(destination[..image.Pixels.Length], image.Width, image.Height, 0, image.StrideBytes);
    }
}
