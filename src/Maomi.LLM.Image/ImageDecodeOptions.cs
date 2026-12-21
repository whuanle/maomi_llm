namespace Maomi.LLM.Image;

/// <summary>Bounds decompression work before allocating image pixels.</summary>
public sealed record ImageDecodeOptions
{
    public int MaximumEncodedBytes { get; init; } = 32 * 1024 * 1024;
    public int MaximumWidth { get; init; } = 8192;
    public int MaximumHeight { get; init; } = 8192;
    public long MaximumDecodedBytes { get; init; } = 256L * 1024 * 1024;
    public long MaximumDecodeWorkingBytes { get; init; } = 512L * 1024 * 1024;
    public bool ApplyOrientation { get; init; } = true;
    public int FrameIndex { get; init; }
    public ImageConversionOptions ConversionOptions { get; init; }

    public static ImageDecodeOptions Default { get; } = new();

    internal void Validate()
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumEncodedBytes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumWidth);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumHeight);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumDecodedBytes);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(MaximumDecodeWorkingBytes);
        ArgumentOutOfRangeException.ThrowIfNegative(FrameIndex);
    }
}
