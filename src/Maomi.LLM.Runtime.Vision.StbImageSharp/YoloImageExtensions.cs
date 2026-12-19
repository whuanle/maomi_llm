namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

public static class YoloImageExtensions
{
    public static IReadOnlyList<YoloBox> Detect(this YoloSession session, string imagePath,
        YoloOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        return Detect(session, YoloImageDecoder.Load(imagePath, cancellationToken), options,
            cancellationToken);
    }

    public static IReadOnlyList<YoloBox> Detect(this YoloSession session, byte[] encodedImage,
        YoloOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        return Detect(session, YoloImageDecoder.Load(encodedImage, cancellationToken), options,
            cancellationToken);
    }

    public static IReadOnlyList<YoloBox> Detect(this YoloSession session,
        ReadOnlyMemory<byte> encodedImage, YoloOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        return Detect(session, YoloImageDecoder.Load(encodedImage, cancellationToken), options,
            cancellationToken);
    }

    public static IReadOnlyList<YoloBox> Detect(this YoloSession session, Stream stream,
        YoloOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        return Detect(session, YoloImageDecoder.Load(stream, cancellationToken), options,
            cancellationToken);
    }

    private static IReadOnlyList<YoloBox> Detect(YoloSession session, YoloDecodedImage decoded,
        YoloOptions? options, CancellationToken cancellationToken)
    {
        YoloImage image = decoded.AsImage();
        return session.Detect(in image, options, cancellationToken);
    }
}
