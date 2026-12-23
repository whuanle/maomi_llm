using System.Buffers;
using SkiaSharp;

namespace Maomi.LLM.Image;

internal sealed class SkiaImageDecoderBackend : IImageDecoderBackend
{
    internal const string Name = "SkiaSharp";
    private const int MaximumPooledRgbaBytes = 16 * 1024 * 1024;
    private static readonly ArrayPool<byte> RgbaPool =
        ArrayPool<byte>.Create(MaximumPooledRgbaBytes, 4);

    public ImageBuffer Decode(ReadOnlySpan<byte> encodedImage,
        ImagePixelFormat destinationFormat, ImageDecodeOptions options,
        CancellationToken cancellationToken)
    {
        var result = DecodePixels(encodedImage, default, destinationFormat, options, cancellationToken);
        return ImageBuffer.Create(result.Owned!, result.Width, result.Height, destinationFormat);
    }

    // Allocate an owning array only when the caller supplies neither a span nor a writer.
    internal static unsafe (int Width, int Height, byte[]? Owned) DecodePixels(
        ReadOnlySpan<byte> encodedImage, Span<byte> destination,
        ImagePixelFormat destinationFormat, ImageDecodeOptions options,
        CancellationToken cancellationToken, IBufferWriter<byte>? writer = null)
    {
        try
        {
            fixed (byte* encoded = encodedImage)
            {
                using SKData data = SKData.Create((IntPtr)encoded, encodedImage.Length);
                using SKCodec? codec = SKCodec.Create(data);
                return Decode(codec, destination, destinationFormat, options, cancellationToken,
                    writer, encodedImage);
            }
        }
        catch (Exception error) when (IsDecodeError(error) &&
            error is not ArgumentException { ParamName: nameof(destination) })
        {
            throw InvalidImage(error);
        }
    }

    private static (int Width, int Height, byte[]? Owned) Decode(SKCodec? codec,
        Span<byte> destination, ImagePixelFormat destinationFormat,
        ImageDecodeOptions options, CancellationToken cancellationToken,
        IBufferWriter<byte>? writer, ReadOnlySpan<byte> encodedImage)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (codec is null)
            throw new InvalidDataException("Invalid or unsupported raster image.");

        SKImageInfo encodedInfo = codec.Info;
        int width = encodedInfo.Width;
        int height = encodedInfo.Height;
        ValidateDimensions(width, height, options);

        if (options.FrameIndex > 0 && options.FrameIndex >= codec.FrameCount)
            throw new InvalidDataException("The requested image frame does not exist.");

        var origin = options.ApplyOrientation ? codec.EncodedOrigin : SKEncodedOrigin.Default;
        bool applyOrientation = origin is not
            (SKEncodedOrigin.TopLeft or SKEncodedOrigin.Default);
        bool nativeLayout = destinationFormat is ImagePixelFormat.Rgba32 or ImagePixelFormat.Bgra32;
        bool directDecode = !applyOrientation && nativeLayout;
        bool swapDimensions = applyOrientation && SwapsDimensions(origin);
        int outputWidth = swapDimensions ? height : width;
        int outputHeight = swapDimensions ? width : height;
        ValidateDimensions(outputWidth, outputHeight, options);
        long pixelCount = (long)outputWidth * outputHeight;
        long encodedPixelCount = (long)width * height;
        if (pixelCount != encodedPixelCount)
            throw new InvalidDataException("Decoded image dimensions exceed the configured limits.");

        long decodedBytes;
        long workingBytes;
        try
        {
            decodedBytes = checked(pixelCount * destinationFormat.BytesPerPixel());
            long rgbaBytes = checked(pixelCount * 4);
            workingBytes = directDecode
                ? decodedBytes
                : checked(rgbaBytes + decodedBytes + (applyOrientation && !nativeLayout ? rgbaBytes : 0));
        }
        catch (OverflowException error)
        {
            throw new InvalidDataException("Decoded image size exceeds supported byte limits.", error);
        }
        if (decodedBytes > options.MaximumDecodedBytes)
            throw new InvalidDataException("Decoded image exceeds the configured byte limit.");
        if (workingBytes > options.MaximumDecodeWorkingBytes)
            throw new InvalidDataException("Decoded image exceeds the configured working byte limit.");

        byte[]? owned = null;
        int length = checked((int)decodedBytes);
        if (writer is not null)
        {
            destination = writer.GetSpan(length);
            if (encodedImage.Overlaps(destination))
                throw new ArgumentException("Encoded image and output must be separate.", nameof(destination));
        }
        else if (destination.IsEmpty)
        {
            owned = directDecode ? new byte[length] : GC.AllocateUninitializedArray<byte>(length);
            destination = owned;
        }
        if (destination.Length < length)
            throw new ArgumentException("Destination is shorter than the decoded image.", nameof(destination));
        destination = destination[..length];
        int outputStride = checked(outputWidth * destinationFormat.BytesPerPixel());

        SKColorType colorType = destinationFormat == ImagePixelFormat.Bgra32
            ? SKColorType.Bgra8888
            : SKColorType.Rgba8888;
        var info = new SKImageInfo(width, height, colorType, SKAlphaType.Unpremul);
        var codecOptions = new SKCodecOptions(options.FrameIndex, -1);
        if (directDecode)
        {
            SKCodecResult directResult;
            unsafe
            {
                fixed (byte* pixels = destination)
                {
                    directResult = codec.GetPixels(info, (IntPtr)pixels, outputStride,
                        codecOptions);
                }
            }
            if (directResult != SKCodecResult.Success)
                throw new InvalidDataException($"Raster image could not be decoded ({directResult}).");
            cancellationToken.ThrowIfCancellationRequested();
            return (width, height, owned);
        }

        if (OperatingSystem.IsWindows() && !applyOrientation &&
            encodedPixelCount * 4 <= MaximumPooledRgbaBytes)
        {
            int rgbaStride = checked(width * 4);
            int rgbaBytes = checked(rgbaStride * height);
            byte[] rgba = RgbaPool.Rent(rgbaBytes);
            try
            {
                SKCodecResult directResult;
                unsafe
                {
                    fixed (byte* pixels = rgba)
                    {
                        directResult = codec.GetPixels(info, (IntPtr)pixels, rgbaStride,
                            codecOptions);
                    }
                }
                if (directResult != SKCodecResult.Success)
                    throw new InvalidDataException(
                        $"Raster image could not be decoded ({directResult}).");

                cancellationToken.ThrowIfCancellationRequested();
                ImageView pooledSource = new(rgba.AsSpan(0, rgbaBytes), width, height, rgbaStride,
                    ImagePixelFormat.Rgba32);
                ImageConverter.Convert(in pooledSource, destination, outputStride, destinationFormat,
                    options.ConversionOptions, cancellationToken);
                return (width, height, owned);
            }
            finally
            {
                RgbaPool.Return(rgba);
            }
        }

        using var bitmap = new SKBitmap(info);
        SKCodecResult result = codec.GetPixels(info, bitmap.GetPixels(), bitmap.RowBytes,
            codecOptions);
        if (result != SKCodecResult.Success)
            throw new InvalidDataException($"Raster image could not be decoded ({result}).");

        cancellationToken.ThrowIfCancellationRequested();
        ImageView source = new(bitmap.GetPixelSpan(), width, height, checked(bitmap.RowBytes),
            ImagePixelFormat.Rgba32);
        if (applyOrientation)
        {
            // The codec can already supply the requested channel order. Rotate those
            // bytes directly into the final span, including caller-owned destinations.
            if (nativeLayout)
            {
                ApplyOrientation(in source, origin, outputWidth, destination, cancellationToken);
                return (outputWidth, outputHeight, owned);
            }
            byte[] oriented = GC.AllocateUninitializedArray<byte>(checked(outputWidth * outputHeight * 4));
            ApplyOrientation(in source, origin, outputWidth, oriented, cancellationToken);
            source = new ImageView(oriented, outputWidth, outputHeight,
                checked(outputWidth * 4), ImagePixelFormat.Rgba32);
        }
        ImageConverter.Convert(in source, destination, outputStride, destinationFormat,
            options.ConversionOptions, cancellationToken);
        return (outputWidth, outputHeight, owned);
    }

    private static void ValidateDimensions(int width, int height, ImageDecodeOptions options)
    {
        if (width <= 0 || width > options.MaximumWidth || height <= 0 ||
            height > options.MaximumHeight)
            throw new InvalidDataException("Decoded image dimensions exceed the configured limits.");
    }

    private static bool SwapsDimensions(SKEncodedOrigin origin) => origin is
        SKEncodedOrigin.LeftTop or SKEncodedOrigin.RightTop or
        SKEncodedOrigin.RightBottom or SKEncodedOrigin.LeftBottom;

    private static void ApplyOrientation(in ImageView source, SKEncodedOrigin origin,
        int width, Span<byte> result, CancellationToken cancellationToken)
    {
        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int x = 0; x < source.Width; x++)
            {
                (int destinationX, int destinationY) = origin switch
                {
                    SKEncodedOrigin.TopRight => (source.Width - 1 - x, y),
                    SKEncodedOrigin.BottomRight => (source.Width - 1 - x, source.Height - 1 - y),
                    SKEncodedOrigin.BottomLeft => (x, source.Height - 1 - y),
                    SKEncodedOrigin.LeftTop => (y, x),
                    SKEncodedOrigin.RightTop => (source.Height - 1 - y, x),
                    SKEncodedOrigin.RightBottom => (source.Height - 1 - y,
                        source.Width - 1 - x),
                    SKEncodedOrigin.LeftBottom => (y, source.Width - 1 - x),
                    _ => throw new InvalidDataException("Unsupported encoded image orientation."),
                };
                int sourceOffset = checked(y * source.StrideBytes + x * 4);
                int destinationOffset = checked((destinationY * width + destinationX) * 4);
                source.Pixels.Slice(sourceOffset, 4).CopyTo(result.Slice(destinationOffset, 4));
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    private static bool IsDecodeError(Exception error) => error is not
        (OperationCanceledException or OutOfMemoryException or DllNotFoundException or
            TypeInitializationException);

    private static InvalidDataException InvalidImage(Exception error) =>
        new("Invalid, corrupt or unsupported raster image.", error);
}
