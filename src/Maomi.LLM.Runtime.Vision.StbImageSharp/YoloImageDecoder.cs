using Maomi.LLM.Image;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed class YoloDecodedImage(ImageBuffer image)
{
    private readonly ImageBuffer _image = image;

    public int Width => _image.Width;
    public int Height => _image.Height;
    public int StrideBytes => Width * 3;
    public ReadOnlySpan<byte> Pixels => _image.Pixels.Span;

    public YoloImage AsImage() => new(Pixels, Width, Height, StrideBytes);
}

internal static class YoloImageDecoder
{
    internal const int MaximumEncodedBytes = 4 * 1024 * 1024;
    internal const int MaximumDimension = 4096;
    internal const long MaximumDecodedBytes = 16L * 1024 * 1024;

    public static YoloDecodedImage Load(string path, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        cancellationToken.ThrowIfCancellationRequested();
        using FileStream stream = File.OpenRead(path);
        return Load(stream, cancellationToken);
    }

    public static YoloDecodedImage Load(byte[] encodedImage, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(encodedImage);
        RejectEncodedLength(encodedImage.LongLength);
        return Decode(encodedImage, cancellationToken);
    }

    public static YoloDecodedImage Load(ReadOnlyMemory<byte> encodedImage,
        CancellationToken cancellationToken)
    {
        RejectEncodedLength(encodedImage.Length);
        cancellationToken.ThrowIfCancellationRequested();
        return Decode(encodedImage.Span, cancellationToken);
    }

    public static YoloDecodedImage Load(Stream stream, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("The image stream must be readable.", nameof(stream));
        cancellationToken.ThrowIfCancellationRequested();
        if (stream.CanSeek && stream.Length - stream.Position > MaximumEncodedBytes)
            throw new InvalidDataException("Encoded image stream exceeds 4 MiB.");
        return Decode(stream, cancellationToken);
    }

    private static YoloDecodedImage Decode(ReadOnlySpan<byte> encoded,
        CancellationToken cancellationToken)
    {
        try
        {
            return new(SkiaImageDecoder.Decode(encoded, ImagePixelFormat.Rgb24, DecodeOptions,
                cancellationToken));
        }
        catch (Exception error) when (error is not OperationCanceledException and not OutOfMemoryException)
        {
            throw new InvalidDataException("Invalid, unsupported or oversized raster image.", error);
        }
    }

    private static YoloDecodedImage Decode(Stream stream, CancellationToken cancellationToken)
    {
        try
        {
            return new(SkiaImageDecoder.Decode(stream, ImagePixelFormat.Rgb24, DecodeOptions,
                cancellationToken));
        }
        catch (Exception error) when (error is not OperationCanceledException and not OutOfMemoryException)
        {
            throw new InvalidDataException("Invalid, unsupported or oversized raster image.", error);
        }
    }

    internal static ImageDecodeOptions DecodeOptions { get; } = new()
    {
        MaximumEncodedBytes = MaximumEncodedBytes,
        MaximumWidth = MaximumDimension,
        MaximumHeight = MaximumDimension,
        MaximumDecodedBytes = MaximumDecodedBytes,
    };

    internal static void RejectEncodedLength(long length)
    {
        if (length > MaximumEncodedBytes)
            throw new InvalidDataException("Encoded image payload exceeds 4 MiB.");
    }
}
