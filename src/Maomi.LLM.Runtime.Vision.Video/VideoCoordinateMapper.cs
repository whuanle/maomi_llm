using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Runtime.Models.Vision.Video;

internal static class VideoCoordinateMapper
{
    internal static YoloBox ToDisplay(YoloBox box, YoloVideoGeometry geometry)
    {
        if (!float.IsFinite(box.X) || !float.IsFinite(box.Y) ||
            !float.IsFinite(box.Width) || !float.IsFinite(box.Height) ||
            !float.IsFinite(box.Confidence))
            throw new ArgumentOutOfRangeException(
                nameof(box),
                "Box coordinates and confidence must be finite.");
        if (geometry.DecodedWidth <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoGeometry.DecodedWidth));
        if (geometry.DecodedHeight <= 0)
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoGeometry.DecodedHeight));
        if (geometry.DisplayWidth < 0)
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoGeometry.DisplayWidth));
        if (geometry.DisplayHeight < 0)
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoGeometry.DisplayHeight));
        if (geometry.RotationDegrees is not (0 or 90 or 180 or 270))
            throw new ArgumentOutOfRangeException(
                nameof(YoloVideoGeometry.RotationDegrees));

        double scaleX = geometry.DisplayWidth / (double)geometry.DecodedWidth;
        double scaleY = geometry.DisplayHeight / (double)geometry.DecodedHeight;
        double x1 = box.X * scaleX;
        double y1 = box.Y * scaleY;
        double x2 = (box.X + (double)box.Width) * scaleX;
        double y2 = (box.Y + (double)box.Height) * scaleY;

        double clippedX1 = Math.Clamp(x1, 0d, geometry.DisplayWidth);
        double clippedY1 = Math.Clamp(y1, 0d, geometry.DisplayHeight);
        double clippedX2 = Math.Clamp(x2, clippedX1, geometry.DisplayWidth);
        double clippedY2 = Math.Clamp(y2, clippedY1, geometry.DisplayHeight);

        return box with
        {
            X = (float)clippedX1,
            Y = (float)clippedY1,
            Width = (float)(clippedX2 - clippedX1),
            Height = (float)(clippedY2 - clippedY1),
        };
    }
}
