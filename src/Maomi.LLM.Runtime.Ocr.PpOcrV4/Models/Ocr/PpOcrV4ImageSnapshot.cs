using System.Buffers;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

namespace Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;

/// <summary>Owns a private immutable copy of tightly packed pixel rows. No caller memory is retained.</summary>
/// <remarks>Creation is a synchronous caller-owned allocation, before Core task admission. Retaining this
/// object after Completion remains the caller's responsibility. Core accounts its full storage per admitted task.</remarks>
public sealed class PpOcrV4ImageSnapshot
{
    private readonly byte[] _pixels;
    private readonly int _length;
    private readonly bool _pooled;
    private int _released;
    private PpOcrV4ImageSnapshot(byte[] pixels, int length, int width, int height, ImagePixelFormat format, bool pooled)
    { _pixels = pixels; _length = length; Width = width; Height = height; Format = format; _pooled = pooled; }

    public int Width { get; }
    public int Height { get; }
    public ImagePixelFormat Format { get; }
    public int PixelBytes => _length;
    /// <summary>Pixel payload plus conservative snapshot and array headers charged by Core.</summary>
    public long RetainedBytes => (long)_pixels.Length + 128;

    /// <summary>Validates dimensions, stride, effective extent, profile aspect and packed-byte limit before allocating.
    /// Copies pixels only, excluding every row's padding and any trailing backing memory.</summary>
    /// <remarks>The source must stay valid and unchanged until this method returns. Afterwards it may be modified,
    /// disposed or returned to its pool. ReadOnlyMemory alone is not an immutability guarantee.</remarks>
    public static PpOcrV4ImageSnapshot CopyFrom(in ImageView image, int maxPixelBytes = 16 * 1024 * 1024,
        CancellationToken cancellationToken = default)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(maxPixelBytes);
        _ = ImagePreprocessor.RecognitionWidth(in image);
        byte[] pixels = image.CopyPackedPixels(maxPixelBytes, cancellationToken);
        return new(pixels, pixels.Length, image.Width, image.Height, image.Format, false);
    }

    internal static PpOcrV4ImageSnapshot RentFrom(in ImageView image, int maxPixelBytes,
        CancellationToken cancellationToken)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(maxPixelBytes);
        _ = ImagePreprocessor.RecognitionWidth(in image);
        image.Validate();
        int rowBytes = checked(image.Width * image.BytesPerPixel);
        int length = checked(rowBytes * image.Height);
        if (length > maxPixelBytes)
            throw new EngineException(EngineError.InputLimitExceeded, "Packed OCR snapshot exceeds its byte limit.", "image");
        byte[] pixels = ArrayPool<byte>.Shared.Rent(length);
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            for (int row = 0; row < image.Height; row++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                image.Pixels.Slice(checked(row * image.StrideBytes), rowBytes)
                    .CopyTo(pixels.AsSpan(row * rowBytes, rowBytes));
            }
            cancellationToken.ThrowIfCancellationRequested();
            return new(pixels, length, image.Width, image.Height, image.Format, true);
        }
        catch { ArrayPool<byte>.Shared.Return(pixels, clearArray: true); throw; }
    }

    internal void Release()
    {
        if (_pooled && Interlocked.Exchange(ref _released, 1) == 0)
            ArrayPool<byte>.Shared.Return(_pixels, clearArray: true);
    }

    internal ImageView View => new(_pixels.AsSpan(0, _length), Width, Height, checked(Width * (int)Format), Format);
}

public static class PpOcrV4ImageSubmission
{
    public static InferenceTask<OcrRecResult> Submit(this InferenceSession<PpOcrV4ImageSnapshot, OcrRecResult> session,
        in ImageView image, InferenceSubmissionOptions? options = null, CancellationToken cancellationToken = default,
        int maxPixelBytes = 16 * 1024 * 1024)
    {
        ArgumentNullException.ThrowIfNull(session);
        PpOcrV4ImageSnapshot input = PpOcrV4ImageSnapshot.RentFrom(in image, maxPixelBytes, cancellationToken);
        try { return session.Submit(input, options, cancellationToken); }
        catch { input.Release(); throw; }
    }
}
