namespace Maomi.LLM.Image;

/// <summary>Defines the contiguous memory layout of a single-image model tensor.</summary>
public enum ImageTensorLayout
{
    /// <summary>Batch-major planar layout with an implicit batch size of one: [1,C,H,W].</summary>
    Nchw,

    /// <summary>Batch-major interleaved layout with an implicit batch size of one: [1,H,W,C].</summary>
    Nhwc,
}
