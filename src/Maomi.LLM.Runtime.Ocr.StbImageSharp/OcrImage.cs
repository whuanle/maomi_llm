using StbImageSharp;

namespace Maomi.LLM.Runtime.Models.Ocr;

/// <summary>Decoded RGB pixels. Crops share storage and can be recognized independently.</summary>
public sealed class OcrImage
{
    private readonly byte[] _pixels;
    private readonly int _offset;
    private readonly int _stride;
    public int Width { get; }
    public int Height { get; }

    private OcrImage(byte[] pixels, int width, int height, int offset, int stride)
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
        using var stream = new MemoryStream(encodedImage, writable: false);
        return Decode(stream, cancellationToken);
    }

    /// <summary>Reads from the current position and leaves the stream open, including non-seekable uploads.</summary>
    public static OcrImage Load(Stream stream, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(stream);
        cancellationToken.ThrowIfCancellationRequested();
        if (stream.CanSeek && stream.Position == 0) return Decode(stream, cancellationToken);
        using var copy = new MemoryStream();
        byte[] buffer = new byte[81920];
        int count;
        while ((count = stream.Read(buffer)) > 0)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (copy.Length + count > 32 * 1024 * 1024)
                throw new InvalidDataException("Buffered image stream exceeds 32 MiB.");
            copy.Write(buffer, 0, count);
        }
        copy.Position = 0;
        return Decode(copy, cancellationToken);
    }

    private static OcrImage Decode(Stream stream, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        var info = ImageInfo.FromStream(stream) ?? throw new InvalidDataException("Invalid or unsupported image.");
        if (info.Width is <= 0 or > 4096 || info.Height is <= 0 or > 4096 ||
            (long)info.Width * info.Height * 3 > 16 * 1024 * 1024)
            throw new InvalidDataException("Image exceeds OCR limits. Crop the image to one text line.");
        token.ThrowIfCancellationRequested();
        stream.Position = 0;
        var image = ImageResult.FromStream(stream, ColorComponents.RedGreenBlue);
        token.ThrowIfCancellationRequested();
        return new(image.Data, image.Width, image.Height, 0, checked(image.Width * 3));
    }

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
            _pixels.AsSpan(_offset + y * _stride + x * 3, 3).CopyTo(pixels.AsSpan(index * 3));
        }
        return new(pixels, width, height, 0, width * 3);
    }

    public ImageView AsView() => new(_pixels.AsSpan(_offset), Width, Height, _stride, ImagePixelFormat.Rgb24);
}
