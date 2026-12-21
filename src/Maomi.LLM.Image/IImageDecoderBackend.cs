namespace Maomi.LLM.Image;

/// <summary>Decodes bounded encoded raster bytes into owned model pixels.</summary>
public interface IImageDecoderBackend
{
    ImageBuffer Decode(ReadOnlySpan<byte> encodedImage,
        ImagePixelFormat destinationFormat, ImageDecodeOptions options,
        CancellationToken cancellationToken);
}
