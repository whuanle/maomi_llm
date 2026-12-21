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
        ArgumentNullException.ThrowIfNull(stream);
        if (!stream.CanRead)
            throw new ArgumentException("The image stream must be readable.", nameof(stream));
        options = ResolveOptions(options);
        _ = destinationFormat.BytesPerPixel();
        cancellationToken.ThrowIfCancellationRequested();
        if (stream.CanSeek)
            RejectEncodedLength(stream.Length - stream.Position, options);

        using var buffer = new MemoryStream();
        byte[] rented = System.Buffers.ArrayPool<byte>.Shared.Rent(81920);
        try
        {
            int count;
            while ((count = stream.Read(rented)) != 0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (buffer.Length + count > options.MaximumEncodedBytes)
                    throw new InvalidDataException("Encoded image exceeds the configured byte limit.");
                buffer.Write(rented.AsSpan(0, count));
            }
        }
        finally
        {
            System.Buffers.ArrayPool<byte>.Shared.Return(rented);
        }

        if (!buffer.TryGetBuffer(out ArraySegment<byte> encoded))
            throw new InvalidOperationException("The encoded image buffer is not publicly exposed.");
        return Decode(backend, encoded.AsSpan(), destinationFormat, options,
            cancellationToken);
    }

    private static ImageDecodeOptions ResolveOptions(ImageDecodeOptions? options)
    {
        ImageDecodeOptions result = options ?? ImageDecodeOptions.Default;
        result.Validate();
        return result;
    }

    private static void RejectEncodedLength(long length, ImageDecodeOptions options)
    {
        if (length < 0 || length > options.MaximumEncodedBytes)
            throw new InvalidDataException("Encoded image exceeds the configured byte limit.");
    }
}
