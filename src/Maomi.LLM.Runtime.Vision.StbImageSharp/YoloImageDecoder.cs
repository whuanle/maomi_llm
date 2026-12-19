using System.Buffers;
using StbImageSharp;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed class YoloDecodedImage(byte[] pixels, int width, int height)
{
    private readonly byte[] _pixels = pixels;

    public int Width { get; } = width;
    public int Height { get; } = height;
    public int StrideBytes => Width * 3;
    public ReadOnlySpan<byte> Pixels => _pixels;

    public YoloImage AsImage() => new(_pixels, Width, Height, StrideBytes);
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
        using var stream = new MemoryStream(encodedImage, writable: false);
        return Decode(stream, cancellationToken);
    }

    public static YoloDecodedImage Load(ReadOnlyMemory<byte> encodedImage,
        CancellationToken cancellationToken)
    {
        RejectEncodedLength(encodedImage.Length);
        cancellationToken.ThrowIfCancellationRequested();
        using var stream = new MemoryStream(encodedImage.ToArray(), writable: false);
        return Decode(stream, cancellationToken);
    }

    public static YoloDecodedImage Load(Stream stream, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("The image stream must be readable.", nameof(stream));
        cancellationToken.ThrowIfCancellationRequested();
        if (stream.CanSeek && stream.Length - stream.Position > MaximumEncodedBytes)
            throw new InvalidDataException("Encoded image stream exceeds 4 MiB.");

        byte[] buffer = ArrayPool<byte>.Shared.Rent(81920);
        try
        {
            using var copy = new MemoryStream();
            int read;
            do
            {
                cancellationToken.ThrowIfCancellationRequested();
                read = stream.Read(buffer, 0, buffer.Length);
                if (read == 0)
                    break;
                if (copy.Length + read > MaximumEncodedBytes)
                    throw new InvalidDataException("Encoded image stream exceeds 4 MiB.");
                copy.Write(buffer, 0, read);
            }
            while (true);

            copy.Position = 0;
            return Decode(copy, cancellationToken);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    private static YoloDecodedImage Decode(Stream stream, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        RejectImageType(stream);
        stream.Position = 0;

        ImageInfo info;
        try
        {
            info = ImageInfo.FromStream(stream)
                ?? throw new InvalidDataException("Invalid or unsupported PNG/JPEG image.");
        }
        catch (Exception error) when (error is not OperationCanceledException and not OutOfMemoryException)
        {
            throw new InvalidDataException("Invalid or unsupported PNG/JPEG image.", error);
        }

        if (info.Width is <= 0 or > MaximumDimension || info.Height is <= 0 or > MaximumDimension ||
            (long)info.Width * info.Height * 3 > MaximumDecodedBytes)
            throw new InvalidDataException("Decoded image exceeds the 4096 by 4096 / 16 MiB limit.");

        cancellationToken.ThrowIfCancellationRequested();
        stream.Position = 0;
        ImageResult image;
        try
        {
            image = ImageResult.FromStream(stream, ColorComponents.RedGreenBlue);
        }
        catch (Exception error) when (error is not OperationCanceledException and not OutOfMemoryException)
        {
            throw new InvalidDataException("Invalid or unsupported PNG/JPEG image.", error);
        }

        cancellationToken.ThrowIfCancellationRequested();
        long expectedBytes = (long)image.Width * image.Height * 3;
        if (image.Width != info.Width || image.Height != info.Height ||
            expectedBytes != image.Data.Length)
            throw new InvalidDataException("Decoded image metadata and RGB24 payload disagree.");

        return new(image.Data, image.Width, image.Height);
    }

    private static void RejectImageType(Stream stream)
    {
        int first = stream.ReadByte();
        int second = stream.ReadByte();
        int third = stream.ReadByte();
        bool isPng = first == 0x89 && second == 0x50 && third == 0x4e;
        bool isJpeg = first == 0xff && second == 0xd8 && third == 0xff;
        if (!isPng && !isJpeg)
            throw new InvalidDataException("Only PNG and JPEG image payloads are supported.");
    }

    private static void RejectEncodedLength(long length)
    {
        if (length > MaximumEncodedBytes)
            throw new InvalidDataException("Encoded image payload exceeds 4 MiB.");
    }
}
