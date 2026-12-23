using System.Buffers;
using System.Runtime.InteropServices;

namespace Maomi.LLM.Image;

/// <summary>Opt-in JPEG decoder for x64. Other formats and images requiring EXIF orientation
/// use SkiaSharp. Native JPEG decoding is synchronous and cannot be interrupted.</summary>
public sealed partial class TurboJpegImageDecoder : IImageDecoderBackend
{
    public static TurboJpegImageDecoder Instance { get; } = new();

    private TurboJpegImageDecoder() { }

    public ImageBuffer Decode(ReadOnlySpan<byte> encodedImage, ImagePixelFormat destinationFormat,
        ImageDecodeOptions options, CancellationToken cancellationToken)
    {
        var result = DecodeJpeg(encodedImage, default, destinationFormat, options, cancellationToken);
        return result.Owned is null
            ? SkiaImageDecoder.Decode(encodedImage, destinationFormat, options, cancellationToken)
            : ImageBuffer.Create(result.Owned, result.Width, result.Height, destinationFormat);
    }

    /// <summary>Decode into a separate, reusable buffer. Discard the contents on failure.
    /// The returned view borrows the written prefix until the next use of the buffer.</summary>
    public static ImageView DecodeInto(ReadOnlySpan<byte> encodedImage, Span<byte> destination,
        out bool usedTurboJpeg, ImagePixelFormat destinationFormat = ImagePixelFormat.Rgba32,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        if (destination.IsEmpty || encodedImage.Overlaps(destination))
            throw new ArgumentException("Provide nonempty storage separate from the encoded image.",
                nameof(destination));

        var result = DecodeJpeg(encodedImage, destination, destinationFormat,
            options ?? ImageDecodeOptions.Default, cancellationToken);
        usedTurboJpeg = result.Width != 0;
        if (!usedTurboJpeg)
            return SkiaImageDecoder.DecodeInto(encodedImage, destination, destinationFormat, options,
                cancellationToken);

        int stride = checked(result.Width * destinationFormat.BytesPerPixel());
        return new ImageView(destination[..checked(stride * result.Height)], result.Width,
            result.Height, stride, destinationFormat);
    }

    /// <summary>Read from the current position without closing the stream.</summary>
    public static ImageView DecodeInto(Stream stream, Span<byte> destination,
        out bool usedTurboJpeg, ImagePixelFormat destinationFormat = ImagePixelFormat.Rgba32,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        byte[] buffer = ImageDecoder.ReadEncoded(stream, destinationFormat, options,
            cancellationToken, out int length);
        try
        {
            return DecodeInto(buffer.AsSpan(0, length), destination, out usedTurboJpeg,
                destinationFormat, options, cancellationToken);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
    }

    // Tensor requests borrow pooled storage. Other calls use the supplied buffer or own
    // a tightly packed array. A zero width selects the SkiaSharp fallback.
    private static unsafe (int Width, int Height, byte[]? Owned, ImageLetterboxLayout Layout) DecodeJpeg(
        ReadOnlySpan<byte> encoded, Span<byte> destination, ImagePixelFormat format,
        ImageDecodeOptions options, CancellationToken cancellationToken, ResizeRequest request = default)
    {
        options.Validate();
        ImageDecoder.RejectEncodedLength(encoded.Length, options);
        cancellationToken.ThrowIfCancellationRequested();
        int channels = format.BytesPerPixel();
        if (RuntimeInformation.ProcessArchitecture != Architecture.X64 ||
            !(OperatingSystem.IsWindows() || OperatingSystem.IsLinux()) ||
            format == ImagePixelFormat.Gray8 || options.FrameIndex != 0 ||
            encoded.Length < 3 || encoded[0] != 0xff || encoded[1] != 0xd8 || encoded[2] != 0xff ||
            (options.ApplyOrientation && encoded.IndexOf("Exif\0\0"u8) >= 0))
            return default;

        // TurboJPEG 3.2 TJPF values. Gray8 uses the core's RGB-to-gray rounding.
        int pixelFormat = format switch
        {
            ImagePixelFormat.Rgb24 => 0,
            ImagePixelFormat.Bgr24 => 1,
            ImagePixelFormat.Rgba32 => 7,
            ImagePixelFormat.Bgra32 => 8,
            ImagePixelFormat.Abgr32 => 9,
            ImagePixelFormat.Argb32 => 10,
            _ => throw new ArgumentOutOfRangeException(nameof(format)),
        };
        nint handle = tj3InitVersion(1, 3002000); // TJINIT_DECOMPRESS
        if (handle == 0)
            throw new InvalidOperationException("Unable to initialize TurboJPEG 3.2.");
        byte[]? rental = null;
        try
        {
            fixed (byte* input = encoded)
            {
                Check(tj3Set(handle, Param.StopOnWarning, 1));
                Check(tj3Set(handle, Param.ScanLimit, 500));
                Check(tj3Set(handle, Param.SaveMarkers, 0));
                Check(tj3DecompressHeader(handle, input, (nuint)encoded.Length));
                int width = tj3Get(handle, Param.Width);
                int height = tj3Get(handle, Param.Height);
                if (width <= 0 || width > options.MaximumWidth ||
                    height <= 0 || height > options.MaximumHeight)
                    throw new InvalidDataException("JPEG dimensions exceed the configured limits.");
                if (tj3Get(handle, Param.Precision) != 8 ||
                    tj3Get(handle, Param.ColorSpace) is < 0 or > 2 ||
                    tj3Get(handle, Param.Lossless) != 0)
                    return default;

                long originalBytes = (long)width * height * channels;
                if (originalBytes > options.MaximumDecodedBytes || originalBytes > int.MaxValue)
                    throw new InvalidDataException("JPEG exceeds the configured pixel buffer limits.");
                Check(tj3Set(handle, Param.MaxPixels, checked(width * height)));
                ImageLetterboxLayout layout = default;
                if (request.Width > 0)
                {
                    layout = ImageProcessor.GetLetterboxLayout(width, height, request.Width,
                        request.Height, request.AllowUpscaling);
                    if (request.UseNativeScaling)
                        SetDecodeScale(handle, layout, ref width, ref height);
                }
                int bytes = checked(width * height * channels);
                if (bytes > options.MaximumDecodeWorkingBytes)
                    throw new InvalidDataException("JPEG exceeds the configured working byte limit.");
                cancellationToken.ThrowIfCancellationRequested();
                byte[]? owned = null;
                if (request.RentBuffer)
                    destination = rental = ArrayPool<byte>.Shared.Rent(bytes);
                else if (destination.IsEmpty)
                    destination = owned = GC.AllocateUninitializedArray<byte>(bytes);
                if (destination.Length < bytes)
                    throw new ArgumentException("Destination is shorter than the decoded image.",
                        nameof(destination));
                fixed (byte* output = destination)
                    Check(tj3Decompress8(handle, input, (nuint)encoded.Length, output, 0, pixelFormat));
                cancellationToken.ThrowIfCancellationRequested();
                var result = (width, height, rental ?? owned, layout);
                rental = null; // The tensor writer returns the buffer after interpolation.
                return result;
            }
        }
        finally
        {
            tj3Destroy(handle);
            if (rental is not null)
                ArrayPool<byte>.Shared.Return(rental);
        }
    }

    private static void Check(int status)
    {
        if (status != 0)
            throw new InvalidDataException("TurboJPEG rejected corrupt or unsupported JPEG data.");
    }

    // Numeric constants and size_t signatures from libjpeg-turbo 3.2 turbojpeg.h.
    private enum Param
    {
        StopOnWarning = 0, Width = 5, Height = 6, Precision = 7, ColorSpace = 8,
        ScanLimit = 13, Lossless = 15, MaxPixels = 24, SaveMarkers = 25,
    }

    [LibraryImport("turbojpeg")]
    private static partial nint tj3InitVersion(int initType, int apiVersion);
    [LibraryImport("turbojpeg")]
    private static partial void tj3Destroy(nint handle);
    [LibraryImport("turbojpeg")]
    private static partial int tj3Set(nint handle, Param param, int value);
    [LibraryImport("turbojpeg")]
    private static partial int tj3Get(nint handle, Param param);
    [LibraryImport("turbojpeg")]
    private static unsafe partial int tj3DecompressHeader(nint handle, byte* input, nuint length);
    [LibraryImport("turbojpeg")]
    private static unsafe partial int tj3Decompress8(nint handle, byte* input, nuint length,
        byte* output, int pitch, int pixelFormat);
}
