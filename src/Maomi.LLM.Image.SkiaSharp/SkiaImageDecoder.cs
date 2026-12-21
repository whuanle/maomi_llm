namespace Maomi.LLM.Image;

/// <summary>Decodes raster images with the opt-in SkiaSharp backend.</summary>
public static class SkiaImageDecoder
{
    private static readonly IImageDecoderBackend Backend = new SkiaImageDecoderBackend();

    public static string BackendName => SkiaImageDecoderBackend.Name;

    public static ImageBuffer Decode(string path,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default) =>
        ImageDecoder.Decode(Backend, path, destinationFormat, options, cancellationToken);

    public static ImageBuffer Decode(byte[] encodedImage,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default) =>
        ImageDecoder.Decode(Backend, encodedImage, destinationFormat, options, cancellationToken);

    public static ImageBuffer Decode(ReadOnlyMemory<byte> encodedImage,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default) =>
        ImageDecoder.Decode(Backend, encodedImage, destinationFormat, options, cancellationToken);

    public static ImageBuffer Decode(ReadOnlySpan<byte> encodedImage,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default) =>
        ImageDecoder.Decode(Backend, encodedImage, destinationFormat, options,
            cancellationToken);

    /// <summary>Decodes from the current position and leaves a caller-owned stream open.</summary>
    public static ImageBuffer Decode(Stream stream,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default) =>
        ImageDecoder.Decode(Backend, stream, destinationFormat, options, cancellationToken);
}
