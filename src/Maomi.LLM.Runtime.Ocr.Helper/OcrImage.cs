using Maomi.LLM.Image;

namespace Maomi.LLM.Runtime.Models.Ocr;

/// <summary>Decoded RGB pixels. Crops share storage and can be recognized independently.</summary>
public sealed partial class OcrImage
{
    private readonly ReadOnlyMemory<byte> _pixels;
    private readonly int _offset;
    private readonly int _stride;
    public int Width { get; }
    public int Height { get; }

    private OcrImage(ReadOnlyMemory<byte> pixels, int width, int height, int offset, int stride)
    {
        _pixels = pixels;
        Width = width;
        Height = height;
        _offset = offset;
        _stride = stride;
    }

    public static OcrImage Load(string path, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        cancellationToken.ThrowIfCancellationRequested();
        using var stream = File.OpenRead(path);
        return Decode(stream, cancellationToken);
    }

    public static OcrImage Load(byte[] encodedImage, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(encodedImage);
        return LoadEncoded(encodedImage, cancellationToken);
    }

    /// <summary>Decode just the supplied bytes. The RGB result owns its pixels.</summary>
    public static OcrImage LoadEncoded(ReadOnlySpan<byte> encodedImage, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ImageBuffer image = SkiaImageDecoder.Decode(encodedImage,
            Maomi.LLM.Image.ImagePixelFormat.Rgb24,
            CreateDecodeOptions(), cancellationToken);
        return new(image.Pixels, image.Width, image.Height, 0, image.StrideBytes);
    }

    public static OcrImage Load(Stream stream, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        cancellationToken.ThrowIfCancellationRequested();
        ImageBuffer image = SkiaImageDecoder.Decode(stream,
            Maomi.LLM.Image.ImagePixelFormat.Rgb24,
            CreateDecodeOptions(), cancellationToken);
        return new(image.Pixels, image.Width, image.Height, 0, image.StrideBytes);
    }

    private static OcrImage Decode(Stream stream, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        ImageBuffer image = SkiaImageDecoder.Decode(stream,
            Maomi.LLM.Image.ImagePixelFormat.Rgb24,
            CreateDecodeOptions(), token);
        return new(image.Pixels, image.Width, image.Height, 0, image.StrideBytes);
    }

    private static ImageDecodeOptions CreateDecodeOptions() => new()
    {
        MaximumEncodedBytes = 32 * 1024 * 1024,
        MaximumWidth = 4096,
        MaximumHeight = 4096,
        MaximumDecodedBytes = 16L * 1024 * 1024,
    };

    /// <summary>Returns a rectangle relative to the upper-left corner of this image.</summary>
    public OcrImage Crop(int x, int y, int width, int height)
    {
        if (x < 0 || x >= Width) throw new ArgumentOutOfRangeException(nameof(x));
        if (y < 0 || y >= Height) throw new ArgumentOutOfRangeException(nameof(y));
        if (width <= 0 || width > Width - x) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0 || height > Height - y) throw new ArgumentOutOfRangeException(nameof(height));
        return new(_pixels, width, height, _offset + y * _stride + x * 3, _stride);
    }

    /// <summary>Rotates by a multiple of 90 degrees clockwise, accepting negative angles.</summary>
    public OcrImage Rotate(int degrees)
    {
        if (degrees % 90 != 0) throw new ArgumentOutOfRangeException(nameof(degrees));
        int angle = (degrees % 360 + 360) % 360;
        if (angle == 0) return this;
        int width = angle == 180 ? Width : Height;
        int height = angle == 180 ? Height : Width;
        byte[] pixels = new byte[width * height * 3];
        for (int y = 0; y < Height; y++)
        for (int x = 0; x < Width; x++)
        {
            int index = angle switch
            {
                90 => x * width + Height - 1 - y,
                180 => (Height - 1 - y) * width + Width - 1 - x,
                _ => (Width - 1 - x) * width + y
            };
            _pixels.Span.Slice(_offset + y * _stride + x * 3, 3)
                .CopyTo(pixels.AsSpan(index * 3));
        }
        return new(pixels, width, height, 0, width * 3);
    }

    public ImageView AsView() => new(_pixels.Span[_offset..], Width, Height, _stride,
        Models.Ocr.ImagePixelFormat.Rgb24);
}
