using Maomi.LLM.Image;

namespace Maomi.LLM.Runtime.Models.Ocr;

/// <summary>Bridges OCR pixel views into model-oriented pixel formats.</summary>
public static class OcrImageViewExtensions
{
    public static ImageBuffer ConvertTo(this in ImageView source,
        Maomi.LLM.Image.ImagePixelFormat format,
        ImageConversionOptions options = default,
        CancellationToken cancellationToken = default)
    {
        source.Validate();
        Maomi.LLM.Image.ImagePixelFormat sourceFormat = source.Format switch
        {
            ImagePixelFormat.Gray8 => Maomi.LLM.Image.ImagePixelFormat.Gray8,
            ImagePixelFormat.Rgb24 => Maomi.LLM.Image.ImagePixelFormat.Rgb24,
            _ => throw new ArgumentOutOfRangeException(nameof(source.Format)),
        };
        var image = new Maomi.LLM.Image.ImageView(source.Pixels, source.Width, source.Height,
            source.StrideBytes, sourceFormat);
        return ImageConverter.Convert(in image, format, options, cancellationToken);
    }
}
