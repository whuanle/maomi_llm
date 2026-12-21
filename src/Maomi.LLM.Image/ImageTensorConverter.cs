using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Image;

/// <summary>Converts packed pixels into normalized single-image model tensors.</summary>
public static class ImageTensorConverter
{
    public static int ValueCount(int width, int height, ImagePixelFormat format)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        return checked(width * height * ChannelCount(format));
    }

    public static int ChannelCount(ImagePixelFormat format) => format switch
    {
        ImagePixelFormat.Gray8 => 1,
        ImagePixelFormat.Rgb24 or ImagePixelFormat.Bgr24 => 3,
        ImagePixelFormat.Rgba32 or ImagePixelFormat.Bgra32 or
            ImagePixelFormat.Argb32 or ImagePixelFormat.Abgr32 => 4,
        _ => throw new ArgumentOutOfRangeException(nameof(format)),
    };

    /// <summary>Converts bytes to CHW with scale 1/255 and no per-channel normalization.</summary>
    public static ImageTensorBuffer ToChw(in ImageView source,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, ImageTensorLayout.Nchw, cancellationToken);

    /// <summary>Converts bytes to a single-image NCHW tensor.</summary>
    public static ImageTensorBuffer ToNchw(in ImageView source,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, ImageTensorLayout.Nchw, cancellationToken);

    /// <summary>Converts bytes to a single-image NHWC tensor.</summary>
    public static ImageTensorBuffer ToNhwc(in ImageView source,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, ImageTensorLayout.Nhwc, cancellationToken);

    /// <summary>Converts bytes to the requested tensor layout.</summary>
    public static ImageTensorBuffer ToTensor(in ImageView source, ImageTensorLayout layout,
        CancellationToken cancellationToken = default)
    {
        Validate(source, layout, cancellationToken);
        float[] values = new float[ValueCount(source.Width, source.Height, source.Format)];
        ToTensor(in source, values, layout, cancellationToken);
        return new(values, ChannelCount(source.Format), source.Width, source.Height, layout);
    }

    /// <summary>Converts to CHW as (byte * scale - mean[channel]) / standardDeviation[channel].</summary>
    public static ImageTensorBuffer ToChw(in ImageView source, ReadOnlySpan<float> mean,
        ReadOnlySpan<float> standardDeviation, float scale = 1f / 255f,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, ImageTensorLayout.Nchw, mean, standardDeviation, scale,
            cancellationToken);

    /// <summary>Converts bytes to a normalized single-image NCHW tensor.</summary>
    public static ImageTensorBuffer ToNchw(in ImageView source, ReadOnlySpan<float> mean,
        ReadOnlySpan<float> standardDeviation, float scale = 1f / 255f,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, ImageTensorLayout.Nchw, mean, standardDeviation, scale,
            cancellationToken);

    /// <summary>Converts bytes to a normalized single-image NHWC tensor.</summary>
    public static ImageTensorBuffer ToNhwc(in ImageView source, ReadOnlySpan<float> mean,
        ReadOnlySpan<float> standardDeviation, float scale = 1f / 255f,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, ImageTensorLayout.Nhwc, mean, standardDeviation, scale,
            cancellationToken);

    /// <summary>Converts bytes to the requested normalized tensor layout.</summary>
    public static ImageTensorBuffer ToTensor(in ImageView source, ImageTensorLayout layout,
        ReadOnlySpan<float> mean, ReadOnlySpan<float> standardDeviation, float scale = 1f / 255f,
        CancellationToken cancellationToken = default)
    {
        Validate(source, layout, cancellationToken);
        ValidateOptions(source.Format, mean, standardDeviation, scale);
        float[] values = new float[ValueCount(source.Width, source.Height, source.Format)];
        ToTensor(in source, values, layout, mean, standardDeviation, scale, cancellationToken);
        return new(values, ChannelCount(source.Format), source.Width, source.Height, layout);
    }

    /// <summary>Writes a normalized CHW tensor using scale 1/255 and no per-channel offset.</summary>
    public static void ToChw(in ImageView source, Span<float> destination,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, destination, ImageTensorLayout.Nchw, [], [], 1f / 255f,
            cancellationToken);

    /// <summary>Writes a normalized single-image tensor using the requested layout.</summary>
    public static void ToTensor(in ImageView source, Span<float> destination,
        ImageTensorLayout layout, CancellationToken cancellationToken = default) =>
        ToTensor(in source, destination, layout, [], [], 1f / 255f, cancellationToken);

    /// <summary>Writes a normalized single-image NCHW tensor into caller-owned storage.</summary>
    public static void ToNchw(in ImageView source, Span<float> destination,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, destination, ImageTensorLayout.Nchw, cancellationToken);

    /// <summary>Writes a normalized single-image NHWC tensor into caller-owned storage.</summary>
    public static void ToNhwc(in ImageView source, Span<float> destination,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, destination, ImageTensorLayout.Nhwc, cancellationToken);

    /// <summary>Writes canonical CHW values into caller-owned storage.</summary>
    public static void ToChw(in ImageView source, Span<float> destination,
        ReadOnlySpan<float> mean, ReadOnlySpan<float> standardDeviation, float scale = 1f / 255f,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, destination, ImageTensorLayout.Nchw, mean, standardDeviation, scale,
            cancellationToken);

    /// <summary>Writes a normalized single-image NCHW tensor into caller-owned storage.</summary>
    public static void ToNchw(in ImageView source, Span<float> destination,
        ReadOnlySpan<float> mean, ReadOnlySpan<float> standardDeviation, float scale = 1f / 255f,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, destination, ImageTensorLayout.Nchw, mean, standardDeviation, scale,
            cancellationToken);

    /// <summary>Writes a normalized single-image NHWC tensor into caller-owned storage.</summary>
    public static void ToNhwc(in ImageView source, Span<float> destination,
        ReadOnlySpan<float> mean, ReadOnlySpan<float> standardDeviation, float scale = 1f / 255f,
        CancellationToken cancellationToken = default) =>
        ToTensor(in source, destination, ImageTensorLayout.Nhwc, mean, standardDeviation, scale,
            cancellationToken);

    /// <summary>Writes canonical normalized values into caller-owned storage.</summary>
    public static void ToTensor(in ImageView source, Span<float> destination,
        ImageTensorLayout layout, ReadOnlySpan<float> mean, ReadOnlySpan<float> standardDeviation,
        float scale = 1f / 255f,
        CancellationToken cancellationToken = default)
    {
        Validate(source, layout, cancellationToken);
        ValidateOptions(source.Format, mean, standardDeviation, scale);
        int channels = ChannelCount(source.Format);
        int plane = checked(source.Width * source.Height);
        int required = checked(channels * plane);
        if (destination.Length < required)
            throw new ArgumentException("Destination tensor is shorter than the image extent.",
                nameof(destination));
        if (source.Pixels.Overlaps(MemoryMarshal.AsBytes(destination)))
            throw new ArgumentException("Source pixels and destination tensor must not overlap.",
                nameof(destination));
        cancellationToken.ThrowIfCancellationRequested();

        bool hasNormalization = !mean.IsEmpty;
        if (layout == ImageTensorLayout.Nchw && source.Format == ImagePixelFormat.Gray8 &&
            Avx2.IsSupported &&
            TryConvertGrayAvx2(in source, destination, mean, standardDeviation, scale,
                hasNormalization, cancellationToken))
            return;
        if (layout == ImageTensorLayout.Nchw &&
            source.Format is ImagePixelFormat.Rgb24 or ImagePixelFormat.Bgr24 &&
            Avx2.IsSupported && Ssse3.IsSupported &&
            TryConvertRgbAvx2(in source, destination, mean, standardDeviation, scale,
                hasNormalization, cancellationToken))
            return;
        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ReadOnlySpan<byte> row = source.Pixels.Slice(y * source.StrideBytes,
                source.Width * source.BytesPerPixel);
            for (int x = 0; x < source.Width; x++)
            {
                int pixelOffset = x * source.BytesPerPixel;
                int spatialOffset = y * source.Width + x;
                ReadOnlySpan<byte> pixel = row.Slice(pixelOffset, source.BytesPerPixel);
                ReadChannels(pixel, source.Format, out byte red, out byte green, out byte blue,
                    out byte alpha);
                if (channels == 1)
                {
                    destination[spatialOffset] = Normalize(red, 0, mean,
                        standardDeviation, scale, hasNormalization);
                    continue;
                }

                if (layout == ImageTensorLayout.Nchw)
                {
                    destination[spatialOffset] = Normalize(red, 0, mean,
                        standardDeviation, scale, hasNormalization);
                    destination[plane + spatialOffset] = Normalize(green, 1, mean,
                        standardDeviation, scale, hasNormalization);
                    destination[2 * plane + spatialOffset] = Normalize(blue, 2, mean,
                        standardDeviation, scale, hasNormalization);
                    if (channels == 4)
                        destination[3 * plane + spatialOffset] = Normalize(alpha, 3, mean,
                            standardDeviation, scale, hasNormalization);
                    continue;
                }

                int outputOffset = spatialOffset * channels;
                destination[outputOffset] = Normalize(red, 0, mean, standardDeviation, scale,
                    hasNormalization);
                destination[outputOffset + 1] = Normalize(green, 1, mean, standardDeviation,
                    scale, hasNormalization);
                destination[outputOffset + 2] = Normalize(blue, 2, mean, standardDeviation,
                    scale, hasNormalization);
                if (channels == 4)
                    destination[outputOffset + 3] = Normalize(alpha, 3, mean,
                        standardDeviation, scale, hasNormalization);
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
    }

    private static bool TryConvertGrayAvx2(in ImageView source, Span<float> destination,
        ReadOnlySpan<float> mean, ReadOnlySpan<float> standardDeviation, float scale,
        bool hasNormalization, CancellationToken cancellationToken)
    {
        if (source.Width < 16)
            return false;
        Vector256<float> vectorScale = Vector256.Create(scale);
        Vector256<float> vectorMean = Vector256.Create(hasNormalization ? mean[0] : 0f);
        Vector256<float> vectorDeviation = Vector256.Create(hasNormalization ?
            standardDeviation[0] : 1f);
        int vectorPixels = source.Width / 8 * 8;
        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ReadOnlySpan<byte> inputRow = source.Pixels.Slice(y * source.StrideBytes, source.Width);
            Span<float> outputRow = destination.Slice(y * source.Width, source.Width);
            for (int x = 0; x < vectorPixels; x += 8)
            {
                ulong packedBytes = MemoryMarshal.Read<ulong>(inputRow.Slice(x));
                Vector128<byte> packed = Vector128.Create(packedBytes).AsByte();
                Vector256<float> values = Vector256.ConvertToSingle(
                    Avx2.ConvertToVector256Int32(packed));
                values = (values * vectorScale - vectorMean) / vectorDeviation;
                MemoryMarshal.Write(MemoryMarshal.AsBytes(outputRow.Slice(x)), values);
            }
            for (int x = vectorPixels; x < source.Width; x++)
                outputRow[x] = Normalize(inputRow[x], 0, mean, standardDeviation, scale,
                    hasNormalization);
        }
        cancellationToken.ThrowIfCancellationRequested();
        return true;
    }

    private static bool TryConvertRgbAvx2(in ImageView source, Span<float> destination,
        ReadOnlySpan<float> mean, ReadOnlySpan<float> standardDeviation, float scale,
        bool hasNormalization, CancellationToken cancellationToken)
    {
        if (source.Width < 8)
            return false;
        bool isBgr = source.Format == ImagePixelFormat.Bgr24;
        Vector128<byte> redMask = ChannelMask(isBgr ? 2 : 0);
        Vector128<byte> greenMask = ChannelMask(1);
        Vector128<byte> blueMask = ChannelMask(isBgr ? 0 : 2);
        Vector256<float> vectorScale = Vector256.Create(scale);
        Vector256<float> redMean = Vector256.Create(hasNormalization ? mean[0] : 0f);
        Vector256<float> greenMean = Vector256.Create(hasNormalization ? mean[1] : 0f);
        Vector256<float> blueMean = Vector256.Create(hasNormalization ? mean[2] : 0f);
        Vector256<float> redDeviation = Vector256.Create(hasNormalization ?
            standardDeviation[0] : 1f);
        Vector256<float> greenDeviation = Vector256.Create(hasNormalization ?
            standardDeviation[1] : 1f);
        Vector256<float> blueDeviation = Vector256.Create(hasNormalization ?
            standardDeviation[2] : 1f);
        int rowBytes = source.Width * 3;
        int vectorPixels = ((rowBytes - 16) / 12 + 1) * 4;
        int plane = source.Width * source.Height;
        for (int y = 0; y < source.Height; y++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ReadOnlySpan<byte> inputRow = source.Pixels.Slice(y * source.StrideBytes,
                source.Width * 3);
            Span<float> redOutput = destination.Slice(y * source.Width, source.Width);
            Span<float> greenOutput = destination.Slice(plane + y * source.Width, source.Width);
            Span<float> blueOutput = destination.Slice(2 * plane + y * source.Width, source.Width);
            for (int x = 0; x < vectorPixels; x += 4)
            {
                Vector128<byte> packed = MemoryMarshal.Read<Vector128<byte>>(
                    inputRow.Slice(x * 3));
                ConvertRgbBlock(packed, redMask, vectorScale, redMean, redDeviation,
                    redOutput.Slice(x));
                ConvertRgbBlock(packed, greenMask, vectorScale, greenMean, greenDeviation,
                    greenOutput.Slice(x));
                ConvertRgbBlock(packed, blueMask, vectorScale, blueMean, blueDeviation,
                    blueOutput.Slice(x));
            }
            for (int x = vectorPixels; x < source.Width; x++)
            {
                int pixelOffset = x * 3;
                byte red = inputRow[pixelOffset + (isBgr ? 2 : 0)];
                byte green = inputRow[pixelOffset + 1];
                byte blue = inputRow[pixelOffset + (isBgr ? 0 : 2)];
                redOutput[x] = Normalize(red, 0, mean, standardDeviation, scale,
                    hasNormalization);
                greenOutput[x] = Normalize(green, 1, mean, standardDeviation, scale,
                    hasNormalization);
                blueOutput[x] = Normalize(blue, 2, mean, standardDeviation, scale,
                    hasNormalization);
            }
        }
        cancellationToken.ThrowIfCancellationRequested();
        return true;
    }

    private static Vector128<byte> ChannelMask(int offset)
    {
        Span<byte> mask = stackalloc byte[16];
        mask.Fill(0xff);
        for (int pixel = 0; pixel < 4; pixel++)
            mask[pixel] = (byte)(pixel * 3 + offset);
        return Vector128.Create(mask);
    }

    private static void ConvertRgbBlock(Vector128<byte> packed, Vector128<byte> mask,
        Vector256<float> scale, Vector256<float> mean, Vector256<float> standardDeviation,
        Span<float> destination)
    {
        Vector256<float> values = Vector256.ConvertToSingle(
            Avx2.ConvertToVector256Int32(Ssse3.Shuffle(packed, mask)));
        values = (values * scale - mean) / standardDeviation;
        MemoryMarshal.Write(MemoryMarshal.AsBytes(destination), values.GetLower());
    }

    private static float Normalize(byte value, int channel, ReadOnlySpan<float> mean,
        ReadOnlySpan<float> standardDeviation, float scale, bool hasNormalization)
    {
        float result = value * scale;
        return hasNormalization
            ? (result - mean[channel]) / standardDeviation[channel]
            : result;
    }

    private static void ValidateOptions(ImagePixelFormat format, ReadOnlySpan<float> mean,
        ReadOnlySpan<float> standardDeviation, float scale)
    {
        if (!float.IsFinite(scale))
            throw new ArgumentOutOfRangeException(nameof(scale));
        int channels = ChannelCount(format);
        if (mean.IsEmpty && standardDeviation.IsEmpty)
            return;
        if (mean.Length != channels || standardDeviation.Length != channels)
            throw new ArgumentException("Mean and standard deviation must contain one value per tensor channel.");
        for (int channel = 0; channel < channels; channel++)
            if (!float.IsFinite(mean[channel]) || !float.IsFinite(standardDeviation[channel]) ||
                standardDeviation[channel] <= 0)
                throw new ArgumentOutOfRangeException(nameof(standardDeviation));
    }

    private static void Validate(in ImageView source, ImageTensorLayout layout,
        CancellationToken cancellationToken)
    {
        if (layout is not (ImageTensorLayout.Nchw or ImageTensorLayout.Nhwc))
            throw new ArgumentOutOfRangeException(nameof(layout));
        source.Validate();
        cancellationToken.ThrowIfCancellationRequested();
    }

    private static void ReadChannels(ReadOnlySpan<byte> pixel, ImagePixelFormat format,
        out byte red, out byte green, out byte blue, out byte alpha)
    {
        if (format == ImagePixelFormat.Gray8)
        {
            red = green = blue = pixel[0];
            alpha = 255;
            return;
        }
        switch (format)
        {
            case ImagePixelFormat.Rgb24:
                red = pixel[0]; green = pixel[1]; blue = pixel[2]; alpha = 255; return;
            case ImagePixelFormat.Bgr24:
                red = pixel[2]; green = pixel[1]; blue = pixel[0]; alpha = 255; return;
            case ImagePixelFormat.Rgba32:
                red = pixel[0]; green = pixel[1]; blue = pixel[2]; alpha = pixel[3]; return;
            case ImagePixelFormat.Bgra32:
                red = pixel[2]; green = pixel[1]; blue = pixel[0]; alpha = pixel[3]; return;
            case ImagePixelFormat.Argb32:
                red = pixel[1]; green = pixel[2]; blue = pixel[3]; alpha = pixel[0]; return;
            case ImagePixelFormat.Abgr32:
                red = pixel[3]; green = pixel[2]; blue = pixel[1]; alpha = pixel[0]; return;
            default:
                throw new ArgumentOutOfRangeException(nameof(format));
        }
    }
}
