namespace Maomi.LLM.Runtime.Models.Ocr;

public enum ImagePixelFormat { Gray8 = 1, Rgb24 = 3 }

/// <summary>A synchronous, borrowed raw pixel view. RGB24 stores R,G,B; padding is never a pixel.</summary>
public readonly ref struct ImageView
{
    public ImageView(ReadOnlySpan<byte> bytes, int width, int height, int stride, ImagePixelFormat format)
    {
        int bpp = format switch { ImagePixelFormat.Gray8 => 1, ImagePixelFormat.Rgb24 => 3, _ => throw new ArgumentOutOfRangeException(nameof(format)) };
        if (width is <= 0 or > 4096 || height is <= 0 or > 4096) throw new ArgumentOutOfRangeException(nameof(width), "Image dimensions must be 1..4096.");
        long row = (long)width * bpp, extent = (long)(height - 1) * stride + row;
        if (stride < row) throw new ArgumentOutOfRangeException(nameof(stride));
        if (extent > 16 * 1024 * 1024) throw new EngineException(EngineError.InputLimitExceeded, "Effective image extent exceeds 16 MiB.", "image");
        if (bytes.Length < extent) throw new ArgumentException("Pixel buffer is shorter than the effective image extent.", nameof(bytes));
        Pixels = bytes; Width = width; Height = height; StrideBytes = stride; Format = format;
    }
    public ReadOnlySpan<byte> Pixels { get; }
    public int Width { get; }
    public int Height { get; }
    public int StrideBytes { get; }
    public ImagePixelFormat Format { get; }
    public int BytesPerPixel => (int)Format;
    // A default ref struct has bypassed its constructor; validate it at every compute boundary.
    public void Validate() { _ = new ImageView(Pixels, Width, Height, StrideBytes, Format); }

    public byte[] CopyPackedPixels(int maxPixelBytes = 16 * 1024 * 1024, CancellationToken cancellationToken = default)
    {
        Validate();
        ArgumentOutOfRangeException.ThrowIfNegative(maxPixelBytes);
        int rowBytes = checked(Width * BytesPerPixel);
        int length = checked(rowBytes * Height);
        if (length > maxPixelBytes)
            throw new EngineException(EngineError.InputLimitExceeded, "Packed OCR snapshot exceeds its byte limit.", "image");
        cancellationToken.ThrowIfCancellationRequested();
        byte[] pixels = new byte[length];
        for (int row = 0; row < Height; row++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Pixels.Slice(checked(row * StrideBytes), rowBytes).CopyTo(pixels.AsSpan(row * rowBytes, rowBytes));
        }
        cancellationToken.ThrowIfCancellationRequested();
        return pixels;
    }
}

