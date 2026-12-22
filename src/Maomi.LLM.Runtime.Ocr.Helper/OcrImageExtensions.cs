namespace Maomi.LLM.Runtime.Models.Ocr;

/// <summary>Convenience APIs for synchronous OCR sessions.</summary>
public static class OcrImageExtensions
{
    public static OcrRecResult Recognize(this IOcrRecognitionSession session, string imagePath,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        return session.Recognize(OcrImage.Load(imagePath, cancellationToken), cancellationToken);
    }

    public static OcrRecResult Recognize(this IOcrRecognitionSession session, byte[] encodedImage,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        return session.Recognize(OcrImage.Load(encodedImage, cancellationToken), cancellationToken);
    }

    public static OcrRecResult Recognize(this IOcrRecognitionSession session, Stream stream,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        return session.Recognize(OcrImage.Load(stream, cancellationToken), cancellationToken);
    }

    public static OcrRecResult Recognize(this IOcrRecognitionSession session, OcrImage image,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentNullException.ThrowIfNull(image);
        return session.Run(image.AsView(), cancellationToken);
    }
}
