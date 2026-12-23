using System.Buffers;
using Maomi.LLM.Image;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

public static class YoloImageExtensions
{
    private const int MaximumIdleBuffers = 4;
    private const int MaximumRetainedBytes = 2 << 20;
    private static readonly Stack<ArrayBufferWriter<byte>> IdleBuffers = new(MaximumIdleBuffers);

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
        ArgumentNullException.ThrowIfNull(encodedImage);
        return Detect(session, encodedImage.AsMemory(), options, cancellationToken);
    }

    public static IReadOnlyList<YoloBox> Detect(this YoloSession session,
        ReadOnlyMemory<byte> encodedImage, YoloOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        YoloImageDecoder.RejectEncodedLength(encodedImage.Length);
        cancellationToken.ThrowIfCancellationRequested();
        ArrayBufferWriter<byte> writer;
        lock (IdleBuffers)
            writer = IdleBuffers.TryPop(out var buffer) ? buffer : new ArrayBufferWriter<byte>();
        try
        {
            int width, height;
            try
            {
                (width, height) = SkiaImageDecoder.DecodeToWriter(encodedImage.Span, writer,
                    ImagePixelFormat.Rgb24, YoloImageDecoder.DecodeOptions, cancellationToken);
            }
            catch (Exception error) when (error is not OperationCanceledException and not OutOfMemoryException)
            {
                throw new InvalidDataException("Invalid, unsupported or oversized raster image.", error);
            }
            var image = new YoloImage(writer.WrittenSpan, width, height, checked(width * 3));
            return session.Detect(in image, options, cancellationToken);
        }
        finally
        {
            // Only the synchronous call above borrows these pixels. A large one-off
            // upload must not keep its decoded buffer alive for the process lifetime.
            if (writer.Capacity <= MaximumRetainedBytes)
            {
                writer.ResetWrittenCount();
                lock (IdleBuffers)
                    if (IdleBuffers.Count < MaximumIdleBuffers)
                        IdleBuffers.Push(writer);
            }
        }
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
