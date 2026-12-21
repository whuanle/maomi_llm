namespace Maomi.LLM.Image;

/// <summary>Owns immutable tightly packed pixels and can expose borrowed views.</summary>
public sealed class ImageBuffer
{
    private readonly byte[] _pixels;

    private ImageBuffer(byte[] pixels, int width, int height, ImagePixelFormat format)
    {
        _pixels = pixels;
        Width = width;
        Height = height;
        Format = format;
    }

    public int Width { get; }
    public int Height { get; }
    public ImagePixelFormat Format { get; }
    public int StrideBytes => checked(Width * Format.BytesPerPixel());
    public ReadOnlyMemory<byte> Pixels => _pixels;
    public ImageView View => new(_pixels, Width, Height, StrideBytes, Format);

    public static ImageBuffer FromPackedPixels(ReadOnlySpan<byte> pixels, int width, int height,
        ImagePixelFormat format, CancellationToken cancellationToken = default)
    {
        ImageView view = new(pixels, width, height, checked(width * format.BytesPerPixel()), format);
        return ImageConverter.Convert(in view, format, default, cancellationToken);
    }

    internal static ImageBuffer Create(byte[] pixels, int width, int height, ImagePixelFormat format) =>
        new(pixels, width, height, format);
}
