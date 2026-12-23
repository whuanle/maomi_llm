namespace Maomi.LLM.Image;

/// <summary>Common geometry transforms used to prepare images for model inference.</summary>
public static class ImageProcessor
{
    /// <summary>Copies a rectangular region from an image without changing its pixel format.</summary>
    public static ImageBuffer Crop(in ImageView source, int x, int y, int width, int height,
        CancellationToken cancellationToken = default)
    {
        ValidateCrop(source, x, y, width, height, cancellationToken);
        byte[] pixels = new byte[checked(width * height * source.BytesPerPixel)];
        Crop(in source, pixels, x, y, width, height, cancellationToken);
        return ImageBuffer.Create(pixels, width, height, source.Format);
    }

    /// <summary>Crops a rectangular region into caller-owned tightly packed storage.</summary>
    public static void Crop(in ImageView source, Span<byte> destination, int x, int y, int width,
        int height, CancellationToken cancellationToken = default)
    {
        ValidateCrop(source, x, y, width, height, cancellationToken);
        int rowBytes = checked(width * source.BytesPerPixel);
        int required = checked(rowBytes * height);
        if (destination.Length < required)
            throw new ArgumentException("Destination buffer is shorter than the crop extent.",
                nameof(destination));
        if (source.Pixels.Overlaps(destination))
            throw new ArgumentException("Source and destination buffers must not overlap.",
                nameof(destination));

        for (int row = 0; row < height; row++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int sourceOffset = (y + row) * source.StrideBytes + x * source.BytesPerPixel;
            source.Pixels.Slice(sourceOffset, rowBytes).CopyTo(destination.Slice(row * rowBytes,
                rowBytes));
        }
    }

    /// <summary>Crops the largest centered rectangle of the requested size.</summary>
    public static ImageBuffer CenterCrop(in ImageView source, int width, int height,
        CancellationToken cancellationToken = default)
    {
        source.Validate();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        if (width > source.Width || height > source.Height)
            throw new ArgumentOutOfRangeException(nameof(width),
                "The crop must fit inside the source image.");
        return Crop(in source, (source.Width - width) / 2, (source.Height - height) / 2,
            width, height, cancellationToken);
    }

    /// <summary>Adds a constant byte value around every packed channel.</summary>
    public static ImageBuffer Pad(in ImageView source, int left, int top, int right, int bottom,
        byte paddingValue = 0, CancellationToken cancellationToken = default)
    {
        ValidatePadding(source, left, top, right, bottom, cancellationToken, out int width,
            out int height);
        byte[] pixels = new byte[checked(width * height * source.BytesPerPixel)];
        Pad(in source, pixels, width * source.BytesPerPixel, left, top, right, bottom,
            paddingValue, cancellationToken);
        return ImageBuffer.Create(pixels, width, height, source.Format);
    }

    /// <summary>Adds padding into caller-owned storage and permits row padding.</summary>
    public static void Pad(in ImageView source, Span<byte> destination, int destinationStride,
        int left, int top, int right, int bottom, byte paddingValue = 0,
        CancellationToken cancellationToken = default)
    {
        ValidatePadding(source, left, top, right, bottom, cancellationToken, out int width,
            out int height);
        int rowBytes = checked(width * source.BytesPerPixel);
        if (destinationStride < rowBytes)
            throw new ArgumentOutOfRangeException(nameof(destinationStride));
        int required = ImageConverter.RequiredExtent(width, height, destinationStride, source.Format);
        if (destination.Length < required)
            throw new ArgumentException("Destination buffer is shorter than the padded extent.",
                nameof(destination));
        if (source.Pixels.Overlaps(destination))
            throw new ArgumentException("Source and destination buffers must not overlap.",
                nameof(destination));

        destination[..required].Fill(paddingValue);
        int sourceRowBytes = checked(source.Width * source.BytesPerPixel);
        for (int row = 0; row < source.Height; row++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int destinationOffset = (top + row) * destinationStride +
                left * source.BytesPerPixel;
            source.Pixels.Slice(row * source.StrideBytes, sourceRowBytes)
                .CopyTo(destination.Slice(destinationOffset, sourceRowBytes));
        }
    }

    /// <summary>Resizes while preserving aspect ratio without exceeding the target rectangle.</summary>
    public static ImageBuffer ResizeToFit(in ImageView source, int width, int height,
        bool allowUpscaling = true, ImageResizeMode mode = ImageResizeMode.Bilinear,
        CancellationToken cancellationToken = default)
    {
        ImageLetterboxLayout layout = GetLetterboxLayout(in source, width, height, allowUpscaling);
        return ImageResizer.Resize(in source, layout.ContentWidth, layout.ContentHeight, mode,
            cancellationToken);
    }

    /// <summary>Aspect-resizes and centers an image inside a fixed-size padded canvas.</summary>
    public static ImageLetterbox Letterbox(in ImageView source, int width, int height,
        byte paddingValue = 0, bool allowUpscaling = true,
        ImageResizeMode mode = ImageResizeMode.Bilinear,
        CancellationToken cancellationToken = default)
    {
        ImageLetterboxLayout layout = GetLetterboxLayout(in source, width, height, allowUpscaling);
        byte[] pixels = GC.AllocateUninitializedArray<byte>(checked(width * height *
            source.BytesPerPixel));
        int stride = checked(width * source.BytesPerPixel);
        FillLetterboxPadding(pixels, stride, source.BytesPerPixel, layout, paddingValue, cancellationToken);
        int offset = checked(layout.Top * stride + layout.Left * source.BytesPerPixel);
        ImageResizer.Resize(in source, pixels.AsSpan(offset), stride, layout.ContentWidth,
            layout.ContentHeight, mode, cancellationToken);
        return new(ImageBuffer.Create(pixels, width, height, source.Format), layout);
    }

    /// <summary>Aspect-resizes and centers an image into caller-owned storage.</summary>
    public static ImageLetterboxLayout Letterbox(in ImageView source, Span<byte> destination,
        int destinationStride, int width, int height, byte paddingValue = 0,
        bool allowUpscaling = true, ImageResizeMode mode = ImageResizeMode.Bilinear,
        CancellationToken cancellationToken = default)
    {
        ImageLetterboxLayout layout = GetLetterboxLayout(in source, width, height, allowUpscaling);
        int rowBytes = checked(width * source.BytesPerPixel);
        if (destinationStride < rowBytes)
            throw new ArgumentOutOfRangeException(nameof(destinationStride));
        int required = ImageConverter.RequiredExtent(width, height, destinationStride, source.Format);
        if (destination.Length < required)
            throw new ArgumentException("Destination buffer is shorter than the letterbox extent.",
                nameof(destination));
        if (source.Pixels.Overlaps(destination))
            throw new ArgumentException("Source and destination buffers must not overlap.",
                nameof(destination));

        cancellationToken.ThrowIfCancellationRequested();
        FillLetterboxPadding(destination[..required], destinationStride, source.BytesPerPixel, layout,
            paddingValue, cancellationToken);
        int offset = checked(layout.Top * destinationStride + layout.Left * source.BytesPerPixel);
        ImageResizer.Resize(in source, destination[offset..], destinationStride, layout.ContentWidth,
            layout.ContentHeight, mode, cancellationToken);
        return layout;
    }

    private static void FillLetterboxPadding(Span<byte> pixels, int stride, int step,
        ImageLetterboxLayout layout, byte value, CancellationToken cancellationToken)
    {
        // Include the inter-row stride bytes in each gap. The last row can end at its last pixel.
        int start = layout.Top * stride + layout.Left * step;
        int content = layout.ContentWidth * step;
        pixels[..start].Fill(value);
        if (content != stride)
        {
            for (int y = 1; y < layout.ContentHeight; y++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                pixels.Slice(start + content, stride - content).Fill(value);
                start += stride;
            }
        }
        else
        {
            start += (layout.ContentHeight - 1) * stride;
        }
        pixels[(start + content)..].Fill(value);
    }

    /// <summary>Calculates contain-fit geometry without allocating or resizing pixels.</summary>
    public static ImageLetterboxLayout GetLetterboxLayout(in ImageView source, int width,
        int height, bool allowUpscaling = true)
    {
        source.Validate();
        return GetLetterboxLayout(source.Width, source.Height, width, height, allowUpscaling);
    }

    internal static ImageLetterboxLayout GetLetterboxLayout(int sourceWidth, int sourceHeight,
        int width, int height, bool allowUpscaling)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sourceWidth);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sourceHeight);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        double scale = Math.Min(width / (double)sourceWidth, height / (double)sourceHeight);
        if (!allowUpscaling)
            scale = Math.Min(1d, scale);
        int contentWidth = Math.Clamp((int)Math.Round(sourceWidth * scale,
            MidpointRounding.ToEven), 1, width);
        int contentHeight = Math.Clamp((int)Math.Round(sourceHeight * scale,
            MidpointRounding.ToEven), 1, height);
        int left = (width - contentWidth) / 2;
        int top = (height - contentHeight) / 2;
        return new(sourceWidth, sourceHeight, width, height, contentWidth, contentHeight, left,
            top, scale);
    }

    private static void ValidateCrop(in ImageView source, int x, int y, int width, int height,
        CancellationToken cancellationToken)
    {
        source.Validate();
        ArgumentOutOfRangeException.ThrowIfNegative(x);
        ArgumentOutOfRangeException.ThrowIfNegative(y);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        if (x > source.Width - width || y > source.Height - height)
            throw new ArgumentOutOfRangeException(nameof(x), "The crop must fit inside the source image.");
        cancellationToken.ThrowIfCancellationRequested();
    }

    private static void ValidatePadding(in ImageView source, int left, int top, int right,
        int bottom, CancellationToken cancellationToken, out int width, out int height)
    {
        source.Validate();
        ArgumentOutOfRangeException.ThrowIfNegative(left);
        ArgumentOutOfRangeException.ThrowIfNegative(top);
        ArgumentOutOfRangeException.ThrowIfNegative(right);
        ArgumentOutOfRangeException.ThrowIfNegative(bottom);
        width = checked(source.Width + left + right);
        height = checked(source.Height + top + bottom);
        _ = checked(width * height * source.BytesPerPixel);
        cancellationToken.ThrowIfCancellationRequested();
    }
}

/// <summary>Describes where letterboxed content is placed and how it was scaled.</summary>
public readonly record struct ImageLetterboxLayout(int SourceWidth, int SourceHeight, int Width,
    int Height, int ContentWidth, int ContentHeight, int Left, int Top, double Scale)
{
    /// <summary>The actual horizontal scale after integer content dimensions are rounded.</summary>
    public double ScaleX => (double)ContentWidth / SourceWidth;

    /// <summary>The actual vertical scale after integer content dimensions are rounded.</summary>
    public double ScaleY => (double)ContentHeight / SourceHeight;
}

/// <summary>An owned letterboxed image and its inverse-geometry metadata.</summary>
public readonly record struct ImageLetterbox(ImageBuffer Image, ImageLetterboxLayout Layout);
