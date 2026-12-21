namespace Maomi.LLM.Image;

/// <summary>Owns an immutable contiguous single-image model tensor.</summary>
public sealed class ImageTensorBuffer
{
    private readonly float[] _values;

    internal ImageTensorBuffer(float[] values, int channels, int width, int height,
        ImageTensorLayout layout)
    {
        _values = values;
        Channels = channels;
        Width = width;
        Height = height;
        Layout = layout;
    }

    public int BatchSize => 1;
    public int Channels { get; }
    public int Width { get; }
    public int Height { get; }
    public ImageTensorLayout Layout { get; }
    public int PlaneLength => checked(Width * Height);
    public ReadOnlyMemory<float> Values => _values;
}
