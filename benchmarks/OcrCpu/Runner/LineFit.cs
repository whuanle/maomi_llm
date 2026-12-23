using Maomi.LLM.Runtime.Models.Ocr;
using Imaging = Maomi.LLM.Image;

internal static class LineFit
{
    // The fixed v4 profile rejects aspect ratios above 320/48. Fit the entire
    // crop to the network canvas in that case. Never silently discard a suffix.
    internal static ImageView Prepare(OcrImage image)
    {
        var view = image.AsView();
        if (image.Width * 48 <= image.Height * 320) return view;
        var rgb = new Imaging.ImageView(view.Pixels, view.Width, view.Height, view.StrideBytes,
            Imaging.ImagePixelFormat.Rgb24);
        var fitted = Imaging.ImageResizer.Resize(rgb, 320, 48);
        return new ImageView(fitted.Pixels.Span, 320, 48, 960, ImagePixelFormat.Rgb24);
    }
}
