using System.Buffers;

namespace Maomi.LLM.Image;

/// <summary>Decodes raster images into bounded, caller-selected packed model pixel formats.</summary>
public static class ImageDecoder
{
    public static ImageBuffer Decode(IImageDecoderBackend backend, string path,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        options = ResolveOptions(options);
        cancellationToken.ThrowIfCancellationRequested();
        using FileStream stream = File.OpenRead(path);
        RejectEncodedLength(stream.Length, options);
        return Decode(backend, stream, destinationFormat, options, cancellationToken);
    }

    public static ImageBuffer Decode(IImageDecoderBackend backend, byte[] encodedImage,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(encodedImage);
        return Decode(backend, encodedImage.AsSpan(), destinationFormat, options,
            cancellationToken);
    }

    public static ImageBuffer Decode(IImageDecoderBackend backend,
        ReadOnlyMemory<byte> encodedImage,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default) =>
        Decode(backend, encodedImage.Span, destinationFormat, options, cancellationToken);

    public static ImageBuffer Decode(IImageDecoderBackend backend,
        ReadOnlySpan<byte> encodedImage,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        options = ResolveOptions(options);
        RejectEncodedLength(encodedImage.Length, options);
        _ = destinationFormat.BytesPerPixel();
        cancellationToken.ThrowIfCancellationRequested();
        ImageBuffer result = backend.Decode(encodedImage, destinationFormat, options,
            cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        return result;
    }

    /// <summary>Decodes from the current position and leaves a caller-owned stream open.</summary>
    public static ImageBuffer Decode(IImageDecoderBackend backend, Stream stream,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        byte[] buffer = ReadEncoded(stream, destinationFormat, options, cancellationToken,
            out int encodedLength);
        try
        {
            return Decode(backend, buffer.AsSpan(0, encodedLength), destinationFormat, options,
                cancellationToken);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    // On success the decoder owns the temporary rental until the codec finishes.
    internal static byte[] ReadEncoded(Stream stream, ImagePixelFormat destinationFormat,
        ImageDecodeOptions? options, CancellationToken cancellationToken, out int encodedLength)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("The image stream must be readable.", nameof(stream));
        options = ResolveOptions(options);
        _ = destinationFormat.BytesPerPixel();
        cancellationToken.ThrowIfCancellationRequested();
        int capacity = 81920;
        if (stream.CanSeek)
        {
            long remaining = stream.Length - stream.Position;
            RejectEncodedLength(remaining, options);
            capacity = (int)remaining;
        }
        byte[] buffer = ArrayPool<byte>.Shared.Rent(capacity);
        encodedLength = 0;
        try
        {
            Span<byte> lookahead = stackalloc byte[1];
            while (true)
            {
                int count = stream.Read(buffer.AsSpan(encodedLength));
                cancellationToken.ThrowIfCancellationRequested();
                if (count == 0)
                    break;
                encodedLength = checked(encodedLength + count);
                if (encodedLength > options.MaximumEncodedBytes)
                    throw new InvalidDataException("Encoded image exceeds the configured byte limit.");
                if (encodedLength != buffer.Length)
                    continue;

                count = stream.Read(lookahead);
                cancellationToken.ThrowIfCancellationRequested();
                if (count == 0)
                    break;
                if ((long)encodedLength + count > options.MaximumEncodedBytes)
                    throw new InvalidDataException("Encoded image exceeds the configured byte limit.");

                int newLength = (int)Math.Min(checked((long)buffer.Length * 2),
                    options.MaximumEncodedBytes);
                if (newLength <= encodedLength)
                    throw new InvalidDataException("Encoded image exceeds the configured byte limit.");
                byte[] grown = ArrayPool<byte>.Shared.Rent(newLength);
                buffer.AsSpan(0, encodedLength).CopyTo(grown);
                ArrayPool<byte>.Shared.Return(buffer);
                buffer = grown;
                buffer[encodedLength++] = lookahead[0];
            }

            return buffer;
        }
        catch
        {
            ArrayPool<byte>.Shared.Return(buffer);
            throw;
        }
    }

    internal static ImageDecodeOptions ResolveOptions(ImageDecodeOptions? options)
    {
        ImageDecodeOptions result = options ?? ImageDecodeOptions.Default;
        result.Validate();
        return result;
    }

    internal static void RejectEncodedLength(long length, ImageDecodeOptions options)
    {
        if (length < 0 || length > options.MaximumEncodedBytes)
            throw new InvalidDataException("Encoded image exceeds the configured byte limit.");
    }
}
