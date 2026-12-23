using System.Buffers;
using System.Text;
using Imaging = Maomi.LLM.Image;

namespace Maomi.LLM.Runtime.Models.Ocr;

/// <summary>Opt-in recognition for 48×320 line models with CTC mean confidence.</summary>
public static class OcrImageOrientationExtensions
{
    /// <summary>
    /// Reads an RGB crop. For tall, low-confidence lines, also tries a quarter turn
    /// in both directions. The session remains owned by the caller.
    /// </summary>
    /// <remarks>
    /// Tuned for the v4 FP32 line recognizer. Each orientation is independently fit
    /// to the 48×320 canvas, compressing overlong crops instead of dropping a suffix.
    /// Requires exclusive use of the session for up to three synchronous calls.
    /// This does not reorder upright glyphs stacked vertically.
    /// </remarks>
    public static OcrRecResult RecognizeWithRotation48x320(this IOcrRecognitionSession session,
        OcrImage image, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentNullException.ThrowIfNull(image);
        cancellationToken.ThrowIfCancellationRequested();
        var source = image.AsView();
        var original = Read(session, source, cancellationToken);
        float initial = original.Text.Length == 0 ? 0f : original.MeanConfidence;
        if (source.Width < 4 || source.Height * 5 < source.Width * 6 || initial >= .7f)
            return original;

        int minLength = Math.Max(2, Length(original.Text) - 1);
        int length = checked(source.Width * source.Height * 3);
        byte[] scratch = ArrayPool<byte>.Shared.Rent(length);
        try
        {
            // The two rotated images never coexist. The session borrows pixels
            // only during Run, and OcrRecResult is an immutable snapshot.
            var best = original;
            double bestScore = -1;
            for (int direction = 0; direction < 2; direction++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                Span<byte> pixels = scratch.AsSpan(0, length);
                Turn(source, pixels, direction == 1, cancellationToken);
                var rotated = new ImageView(pixels, source.Height, source.Width, source.Height * 3,
                    ImagePixelFormat.Rgb24);
                var candidate = Read(session, rotated, cancellationToken);
                if (candidate.MeanConfidence < .55f || candidate.MeanConfidence < initial + .02f)
                    continue;
                int count = Length(candidate.Text);
                if (count < minLength) continue;
                // Discourage short but confident fragments. Equal scores keep
                // the first (counterclockwise) candidate.
                double score = candidate.MeanConfidence + .017 * Math.Min(count, 6);
                if (score > bestScore)
                {
                    bestScore = score;
                    best = candidate;
                }
            }
            return best;
        }
        finally
        {
            scratch.AsSpan(0, length).Clear();
            ArrayPool<byte>.Shared.Return(scratch);
        }
    }

    private static int Length(string text)
    {
        int count = 0;
        foreach (var _ in text.AsSpan().Trim().EnumerateRunes()) count++;
        return count;
    }

    private static OcrRecResult Read(IOcrRecognitionSession session, ImageView source, CancellationToken token)
    {
        if (source.Width * 48 <= source.Height * 320)
            return session.Run(in source, token);
        var view = new Imaging.ImageView(source.Pixels, source.Width, source.Height, source.StrideBytes,
            Imaging.ImagePixelFormat.Rgb24);
        var resized = Imaging.ImageResizer.Resize(view, 320, 48, cancellationToken: token);
        var fitted = new ImageView(resized.Pixels.Span, 320, 48, 960, ImagePixelFormat.Rgb24);
        return session.Run(in fitted, token);
    }

    // The original crop may start mid-row inside a much larger decoded image.
    private static void Turn(ImageView source, Span<byte> destination, bool clockwise, CancellationToken token)
    {
        int stride = 3 * source.Height;
        for (int y = 0; y < source.Height; y++)
        {
            token.ThrowIfCancellationRequested();
            var row = source.Pixels.Slice(y * source.StrideBytes, source.Width * 3);
            int offset = clockwise ? stride - (y + 1) * 3 : (source.Width - 1) * stride + y * 3;
            int delta = clockwise ? stride : -stride;
            for (int x = 0; x < row.Length; x += 3, offset += delta)
                row.Slice(x, 3).CopyTo(destination.Slice(offset, 3));
        }
    }
}
