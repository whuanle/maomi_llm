namespace Maomi.LLM.Image;

/// <summary>A synchronous borrowed view of packed or strided raw pixels.</summary>
public readonly ref struct ImageView
{
    public ImageView(ReadOnlySpan<byte> pixels, int width, int height, int strideBytes,
        ImagePixelFormat format)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        int rowBytes = checked(width * format.BytesPerPixel());
        if (strideBytes < rowBytes)
            throw new ArgumentOutOfRangeException(nameof(strideBytes));
        long extent = checked((long)(height - 1) * strideBytes + rowBytes);
        if (extent > int.MaxValue || pixels.Length < extent)
            throw new ArgumentException("Pixel buffer is shorter than the image extent.", nameof(pixels));

        Pixels = pixels;
        Width = width;
        Height = height;
        StrideBytes = strideBytes;
        Format = format;
    }

    public ReadOnlySpan<byte> Pixels { get; }
    public int Width { get; }
    public int Height { get; }
    public int StrideBytes { get; }
    public ImagePixelFormat Format { get; }
    public int BytesPerPixel => Format.BytesPerPixel();

    public void Validate() => _ = new ImageView(Pixels, Width, Height, StrideBytes, Format);
}
