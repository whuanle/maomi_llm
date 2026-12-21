using SkiaSharp;

namespace Maomi.LLM.Image;

internal sealed class SkiaImageDecoderBackend : IImageDecoderBackend
{
    internal const string Name = "SkiaSharp";

    public ImageBuffer Decode(ReadOnlySpan<byte> encodedImage,
        ImagePixelFormat destinationFormat, ImageDecodeOptions options,
        CancellationToken cancellationToken)
    {
        try
        {
            using SKData data = SKData.CreateCopy(encodedImage);
            using SKCodec? codec = SKCodec.Create(data);
            return Decode(codec, destinationFormat, options, cancellationToken);
        }
        catch (Exception error) when (IsDecodeError(error))
        {
            throw InvalidImage(error);
        }
    }

    private static ImageBuffer Decode(SKCodec? codec, ImagePixelFormat destinationFormat,
        ImageDecodeOptions options, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (codec is null)
            throw new InvalidDataException("Invalid or unsupported raster image.");

        int width = codec.Info.Width;
        int height = codec.Info.Height;
        ValidateDimensions(width, height, options);

        int frameCount = codec.FrameCount;
        if (options.FrameIndex > 0 && options.FrameIndex >= frameCount)
            throw new InvalidDataException("The requested image frame does not exist.");

        bool applyOrientation = options.ApplyOrientation && codec.EncodedOrigin is not
            (SKEncodedOrigin.TopLeft or SKEncodedOrigin.Default);
        bool swapDimensions = applyOrientation && SwapsDimensions(codec.EncodedOrigin);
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
            workingBytes = checked(rgbaBytes + decodedBytes + (applyOrientation ? rgbaBytes : 0));
        }
        catch (OverflowException error)
        {
            throw new InvalidDataException("Decoded image size exceeds supported byte limits.", error);
        }
        if (decodedBytes > options.MaximumDecodedBytes)
            throw new InvalidDataException("Decoded image exceeds the configured byte limit.");
        if (workingBytes > options.MaximumDecodeWorkingBytes)
            throw new InvalidDataException("Decoded image exceeds the configured working byte limit.");

        var info = new SKImageInfo(width, height, SKColorType.Rgba8888, SKAlphaType.Unpremul);
        using var bitmap = new SKBitmap(info);
        var codecOptions = new SKCodecOptions(options.FrameIndex, -1);
        SKCodecResult result = codec.GetPixels(info, bitmap.GetPixels(), bitmap.RowBytes,
            codecOptions);
        if (result != SKCodecResult.Success)
            throw new InvalidDataException($"Raster image could not be decoded ({result}).");

        cancellationToken.ThrowIfCancellationRequested();
        ImageView source = new(bitmap.GetPixelSpan(), width, height,
            checked(bitmap.RowBytes), ImagePixelFormat.Rgba32);
        if (applyOrientation)
        {
            byte[] oriented = ApplyOrientation(in source, codec.EncodedOrigin, cancellationToken,
                out int orientedWidth, out int orientedHeight);
            source = new ImageView(oriented, orientedWidth, orientedHeight,
                checked(orientedWidth * 4), ImagePixelFormat.Rgba32);
            return ImageConverter.Convert(in source, destinationFormat, options.ConversionOptions,
                cancellationToken);
        }
        return ImageConverter.Convert(in source, destinationFormat, options.ConversionOptions,
            cancellationToken);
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

    private static byte[] ApplyOrientation(in ImageView source, SKEncodedOrigin origin,
        CancellationToken cancellationToken, out int width, out int height)
    {
        bool swapDimensions = SwapsDimensions(origin);
        width = swapDimensions ? source.Height : source.Width;
        height = swapDimensions ? source.Width : source.Height;
        byte[] result = new byte[checked(width * height * 4)];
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
                source.Pixels.Slice(sourceOffset, 4).CopyTo(result.AsSpan(destinationOffset, 4));
            }
        }
        return result;
    }

    private static bool IsDecodeError(Exception error) => error is not
        (OperationCanceledException or OutOfMemoryException or DllNotFoundException or
            TypeInitializationException);

    private static InvalidDataException InvalidImage(Exception error) =>
        new("Invalid, corrupt or unsupported raster image.", error);
}
