using System.Buffers;
using System.Runtime.InteropServices;

namespace Maomi.LLM.Image;

/// <summary>Original model geometry and actual intermediate RGBA dimensions.</summary>
public readonly record struct TurboJpegTensorResult(ImageLetterboxLayout Layout, int DecodedWidth,
    int DecodedHeight, bool UsedTurboJpeg)
{
    public bool IsScaled => DecodedWidth != Layout.SourceWidth || DecodedHeight != Layout.SourceHeight;
}

public sealed partial class TurboJpegImageDecoder
{
    private readonly record struct ResizeRequest(int Width, int Height, bool AllowUpscaling,
        bool UseNativeScaling, bool RentBuffer);

    /// <summary>Decode owned RGB24 pixels for a downstream aspect-preserving resize.
    /// Native scaling is opt-in. The returned intermediate can be larger than the target.
    /// The downstream model still owns the final resize, normalization and padding.</summary>
    public static ImageBuffer DecodeForResize(ReadOnlySpan<byte> encodedImage,
        int targetWidth, int targetHeight, out bool isScaled, bool useNativeScaling = false,
        ImageDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetWidth);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(targetHeight);
        options ??= ImageDecodeOptions.Default;
        var decoded = DecodeJpeg(encodedImage, default, ImagePixelFormat.Rgb24, options,
            cancellationToken, new(targetWidth, targetHeight, false, useNativeScaling, false));
        isScaled = decoded.Width != decoded.Layout.SourceWidth ||
            decoded.Height != decoded.Layout.SourceHeight;
        return decoded.Owned is null
            ? SkiaImageDecoder.Decode(encodedImage, ImagePixelFormat.Rgb24, options, cancellationToken)
            : ImageBuffer.Create(decoded.Owned, decoded.Width, decoded.Height, ImagePixelFormat.Rgb24);
    }

    /// <summary>Decode to a normalized RGB tensor using temporary RGBA storage.
    /// Native IDCT downscaling is opt-in because it can change pixel values.
    /// The returned layout always maps to the original oriented image.</summary>
    public static TurboJpegTensorResult DecodeToNchw(ReadOnlySpan<byte> encodedImage,
        Span<float> destination, int width, int height, bool useNativeScaling = false,
        byte paddingValue = 114, bool allowUpscaling = true, ImageDecodeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        int count = ImageTensorConverter.ValueCount(width, height, ImagePixelFormat.Rgb24);
        if (destination.Length < count)
            throw new ArgumentException("Destination tensor is too short.", nameof(destination));
        destination = destination[..count];
        if (encodedImage.Overlaps(MemoryMarshal.AsBytes(destination)))
            throw new ArgumentException("Input and tensor must not overlap.", nameof(destination));

        options ??= ImageDecodeOptions.Default;
        var decoded = DecodeJpeg(encodedImage, default, ImagePixelFormat.Rgba32, options,
            cancellationToken, new(width, height, allowUpscaling, useNativeScaling, true));
        if (decoded.Owned is null)
        {
            var image = SkiaImageDecoder.Decode(encodedImage, ImagePixelFormat.Rgba32, options,
                cancellationToken);
            var layout = ImageTensorConverter.LetterboxToNchw(image.View, destination, width, height,
                paddingValue, allowUpscaling, options.ConversionOptions, cancellationToken);
            return new(layout, image.Width, image.Height, false);
        }

        try
        {
            var source = new ImageView(decoded.Owned, decoded.Width, decoded.Height,
                checked(decoded.Width * 4), ImagePixelFormat.Rgba32);
            // IDCT rounds each side up. Recomputing the layout from this view could
            // move the padding by a pixel and break the inverse box transform.
            // TJPF_RGBA always supplies an opaque alpha byte for decoded JPEG pixels.
            ImageResizer.ResizeToTensor(in source, destination, decoded.Layout, paddingValue,
                options.ConversionOptions, cancellationToken, knownOpaque: true);
            return new(decoded.Layout, decoded.Width, decoded.Height, true);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(decoded.Owned);
        }
    }

    /// <summary>Read from the current stream position without closing the stream.</summary>
    public static TurboJpegTensorResult DecodeToNchw(Stream stream, Span<float> destination,
        int width, int height, bool useNativeScaling = false, byte paddingValue = 114,
        bool allowUpscaling = true, ImageDecodeOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        byte[] encoded = ImageDecoder.ReadEncoded(stream, ImagePixelFormat.Rgba32, options,
            cancellationToken, out int length);
        try
        {
            return DecodeToNchw(encoded.AsSpan(0, length), destination, width, height,
                useNativeScaling, paddingValue, allowUpscaling, options, cancellationToken);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(encoded);
        }
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ScalingFactor
    {
        public int Numerator;
        public int Denominator;

        internal readonly int Scale(int size) =>
            checked((int)(((long)size * Numerator + Denominator - 1) / Denominator));
    }

    private static unsafe void SetDecodeScale(nint handle, ImageLetterboxLayout layout,
        ref int width, ref int height)
    {
        if (width <= layout.ContentWidth && height <= layout.ContentHeight)
            return;

        ScalingFactor* factors = tj3GetScalingFactors(out int count);
        if (factors == null || count <= 0)
            throw new InvalidOperationException("TurboJPEG scaling factors are unavailable.");
        var best = new ScalingFactor { Numerator = 1, Denominator = 1 };
        for (int i = 0; i < count; i++)
        {
            var factor = factors[i];
            if (factor.Numerator <= 0 || factor.Denominator <= 0 ||
                (long)factor.Numerator * best.Denominator >= (long)best.Numerator * factor.Denominator)
                continue;
            if (factor.Scale(width) >= layout.ContentWidth && factor.Scale(height) >= layout.ContentHeight)
                best = factor;
        }
        if (best.Numerator == best.Denominator)
            return;
        Check(tj3SetScalingFactor(handle, best));
        width = best.Scale(width);
        height = best.Scale(height);
    }

    [LibraryImport("turbojpeg")]
    private static unsafe partial ScalingFactor* tj3GetScalingFactors(out int count);

    [LibraryImport("turbojpeg")]
    private static partial int tj3SetScalingFactor(nint handle, ScalingFactor factor);
}
