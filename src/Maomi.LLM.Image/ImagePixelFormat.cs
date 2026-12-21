namespace Maomi.LLM.Image;

public enum ImagePixelFormat
{
    Gray8,
    Rgb24,
    Bgr24,
    Rgba32,
    Bgra32,
    Argb32,
    Abgr32,
}

public static class ImagePixelFormatExtensions
{
    public static int BytesPerPixel(this ImagePixelFormat format) => format switch
    {
        ImagePixelFormat.Gray8 => 1,
        ImagePixelFormat.Rgb24 or ImagePixelFormat.Bgr24 => 3,
        ImagePixelFormat.Rgba32 or ImagePixelFormat.Bgra32 or
            ImagePixelFormat.Argb32 or ImagePixelFormat.Abgr32 => 4,
        _ => throw new ArgumentOutOfRangeException(nameof(format)),
    };
}
