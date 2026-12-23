using System.Buffers;
using System.Runtime.InteropServices;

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

    /// <summary>Decodes tightly packed pixels into caller-owned storage. The returned view
    /// borrows only the written prefix and is valid until that storage is reused.</summary>
    /// <remarks>Use separate input and output buffers. On failure, discard the output.</remarks>
    public static ImageView DecodeInto(ReadOnlySpan<byte> encodedImage, Span<byte> destination,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        options = ImageDecoder.ResolveOptions(options);
        ImageDecoder.RejectEncodedLength(encodedImage.Length, options);
        int channels = destinationFormat.BytesPerPixel();
        cancellationToken.ThrowIfCancellationRequested();
        if (destination.IsEmpty || encodedImage.Overlaps(destination))
            throw new ArgumentException("Provide nonempty storage separate from the encoded image.",
                nameof(destination));
        var result = SkiaImageDecoderBackend.DecodePixels(encodedImage, destination,
            destinationFormat, options, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        int stride = checked(result.Width * channels);
        return new ImageView(destination[..checked(stride * result.Height)], result.Width,
            result.Height, stride, destinationFormat);
    }

    /// <summary>Appends packed pixels to a writer after checking the image dimensions
    /// and byte limits. Returns the oriented width and height. The writer advances only
    /// after a successful decode. Input and output storage must be separate.</summary>
    public static (int Width, int Height) DecodeToWriter(ReadOnlySpan<byte> encodedImage,
        IBufferWriter<byte> writer, ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(writer);
        options = ImageDecoder.ResolveOptions(options);
        ImageDecoder.RejectEncodedLength(encodedImage.Length, options);
        int channels = destinationFormat.BytesPerPixel();
        cancellationToken.ThrowIfCancellationRequested();
        var result = SkiaImageDecoderBackend.DecodePixels(encodedImage, default,
            destinationFormat, options, cancellationToken, writer);
        cancellationToken.ThrowIfCancellationRequested();
        writer.Advance(checked(result.Width * result.Height * channels));
        return (result.Width, result.Height);
    }

    /// <summary>Decodes from the current stream position without closing it.
    /// The returned view borrows the caller's destination until it is reused.</summary>
    public static ImageView DecodeInto(Stream stream, Span<byte> destination,
        ImagePixelFormat destinationFormat = ImagePixelFormat.Rgb24,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        byte[] buffer = ImageDecoder.ReadEncoded(stream, destinationFormat, options,
            cancellationToken, out int length);
        try
        {
            return DecodeInto(buffer.AsSpan(0, length), destination, destinationFormat, options,
                cancellationToken);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    /// <summary>Decodes, letterboxes and writes normalized RGB planes using reusable RGBA32
    /// scratch storage. Returns the layout for mapping model coordinates to the source image.</summary>
    public static ImageLetterboxLayout DecodeToNchw(ReadOnlySpan<byte> encodedImage,
        Span<byte> rgbaBuffer, Span<float> destination, int width, int height,
        byte paddingValue = 114, bool allowUpscaling = true, ImageDecodeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        int count = ImageTensorConverter.ValueCount(width, height, ImagePixelFormat.Rgb24);
        if (destination.Length < count)
            throw new ArgumentException("Destination tensor is too short.", nameof(destination));
        Span<byte> output = MemoryMarshal.AsBytes(destination[..count]);
        if (rgbaBuffer.Overlaps(output) || encodedImage.Overlaps(output))
            throw new ArgumentException("Input and scratch buffers must not overlap the tensor.",
                nameof(destination));

        ImageView source = DecodeInto(encodedImage, rgbaBuffer, ImagePixelFormat.Rgba32, options,
            cancellationToken);
        return ImageTensorConverter.LetterboxToNchw(in source, destination, width, height,
            paddingValue, allowUpscaling, options?.ConversionOptions ?? default, cancellationToken);
    }

    /// <summary>Reads from the current stream position and leaves the stream open.
    /// Provide four bytes of scratch storage per source pixel and three floats per output pixel.</summary>
    public static ImageLetterboxLayout DecodeToNchw(Stream stream, Span<byte> rgbaBuffer,
        Span<float> destination, int width, int height, byte paddingValue = 114,
        bool allowUpscaling = true, ImageDecodeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        byte[] encoded = ImageDecoder.ReadEncoded(stream, ImagePixelFormat.Rgba32, options,
            cancellationToken, out int length);
        try
        {
            return DecodeToNchw(encoded.AsSpan(0, length), rgbaBuffer, destination, width, height,
                paddingValue, allowUpscaling, options, cancellationToken);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(encoded);
        }
    }
}
