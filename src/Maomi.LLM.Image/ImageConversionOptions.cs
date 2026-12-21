namespace Maomi.LLM.Image;

/// <summary>Alpha compositing policy used when a source alpha channel is removed.</summary>
public readonly record struct ImageConversionOptions(byte BackgroundRed, byte BackgroundGreen,
    byte BackgroundBlue)
{
    /// <summary>Composites transparent pixels onto black.</summary>
    public static ImageConversionOptions Default => default;
}
