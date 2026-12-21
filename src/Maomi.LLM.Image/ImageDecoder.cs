namespace Maomi.LLM.Image;

/// <summary>Decodes raster images into bounded, caller-selected packed model pixel formats.</summary>
public static class ImageDecoder
{
    public static string BackendName => SkiaImageDecoderBackend.Name;

    public static ImageBuffer Decode(string path,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        options = ResolveOptions(options);
        cancellationToken.ThrowIfCancellationRequested();
        using FileStream stream = File.OpenRead(path);
        RejectEncodedLength(stream.Length, options);
        return Decode(stream, destinationFormat, options, cancellationToken);
    }

    public static ImageBuffer Decode(byte[] encodedImage,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(encodedImage);
        return Decode(encodedImage.AsSpan(), destinationFormat, options, cancellationToken);
    }

    public static ImageBuffer Decode(ReadOnlyMemory<byte> encodedImage,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default) =>
        Decode(encodedImage.Span, destinationFormat, options, cancellationToken);

    public static ImageBuffer Decode(ReadOnlySpan<byte> encodedImage,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        options = ResolveOptions(options);
        RejectEncodedLength(encodedImage.Length, options);
        _ = destinationFormat.BytesPerPixel();
        cancellationToken.ThrowIfCancellationRequested();
        return SkiaImageDecoderBackend.Decode(encodedImage, destinationFormat, options,
            cancellationToken);
    }

    /// <summary>Decodes from the current position and leaves a caller-owned stream open.</summary>
    public static ImageBuffer Decode(Stream stream,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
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
        return SkiaImageDecoderBackend.Decode(encoded.AsSpan(), destinationFormat, options,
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
