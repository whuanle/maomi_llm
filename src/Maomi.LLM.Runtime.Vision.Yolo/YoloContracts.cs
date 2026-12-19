namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

public enum YoloPixelFormat { Rgb24 = 3 }

public readonly record struct YoloBox(
    float X,
    float Y,
    float Width,
    float Height,
    int ClassId,
    string ClassName,
    float Confidence);

public sealed record YoloOptions
{
    internal const int MaximumDetections = 10_000;

    public float ConfidenceThreshold { get; init; } = 0.25f;
    public float IouThreshold { get; init; } = 0.45f;
    public int MaxDetections { get; init; } = 300;

    internal void Validate()
    {
        if (!float.IsFinite(ConfidenceThreshold) || ConfidenceThreshold is < 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(ConfidenceThreshold), "Confidence threshold must be finite and in [0,1].");
        if (!float.IsFinite(IouThreshold) || IouThreshold is < 0 or > 1)
            throw new ArgumentOutOfRangeException(nameof(IouThreshold), "IoU threshold must be finite and in [0,1].");
        if (MaxDetections is < 1 or > MaximumDetections)
            throw new ArgumentOutOfRangeException(nameof(MaxDetections), $"Maximum detections must be in 1..{MaximumDetections}.");
    }
}

public readonly ref struct YoloImage
{
    public YoloImage(ReadOnlySpan<byte> pixels, int width, int height, int stride)
    {
        Pixels = pixels;
        Width = width;
        Height = height;
        StrideBytes = stride;
        Validate();
    }

    public ReadOnlySpan<byte> Pixels { get; }
    public int Width { get; }
    public int Height { get; }
    public int StrideBytes { get; }

    public void Validate() => Validate(Pixels, Width, Height, StrideBytes);

    private static void Validate(ReadOnlySpan<byte> pixels, int width, int height, int stride)
    {
        if (width is <= 0 or > 4096)
            throw new ArgumentOutOfRangeException(nameof(width), "Image width must be 1..4096.");
        if (height is <= 0 or > 4096)
            throw new ArgumentOutOfRangeException(nameof(height), "Image height must be 1..4096.");

        long rowBytes = (long)width * (int)YoloPixelFormat.Rgb24;
        if (stride < rowBytes)
            throw new ArgumentOutOfRangeException(nameof(stride));

        long extent = (long)(height - 1) * stride + rowBytes;
        if (extent > 16 * 1024 * 1024)
            throw new EngineException(EngineError.InputLimitExceeded, "Effective image extent exceeds 16 MiB.", "image");
        if (pixels.Length < extent)
            throw new ArgumentException("Pixel buffer is shorter than the effective image extent.", nameof(pixels));
    }
}
