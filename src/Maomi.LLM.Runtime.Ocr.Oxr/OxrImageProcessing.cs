namespace Maomi.LLM.Runtime.Models.Ocr.Oxr;

// Pixel resampling matches Pillow's separable 8-bit bilinear fixed-point contract.
// Learned position embeddings use a separate PyTorch bicubic interpolation below.
internal static class OxrImageProcessing
{
    internal static (int Height, int Width) ResizeShape(int height, int width, int minPixels, int maxPixels)
    {
        const int factor = 32;
        if (height < factor || width < factor)
        {
            if (height < width) { width = checked((int)Math.Round((double)factor / height * width, MidpointRounding.ToEven)); height = factor; }
            else { height = checked((int)Math.Round((double)factor / width * height, MidpointRounding.ToEven)); width = factor; }
        }
        else if ((double)Math.Max(height, width) / Math.Min(height, width) > 200)
        { if (height > width) height = 200 * width; else width = 200 * height; }
        int h = checked((int)Math.Round(height / 32d, MidpointRounding.ToEven) * 32), w = checked((int)Math.Round(width / 32d, MidpointRounding.ToEven) * 32);
        if ((long)h * w > maxPixels)
        {
            double beta = Math.Sqrt((double)height * width / maxPixels);
            h = checked((int)Math.Floor(height / beta / 32) * 32); w = checked((int)Math.Floor(width / beta / 32) * 32);
        }
        else if ((long)h * w < minPixels)
        {
            double beta = Math.Sqrt((double)minPixels / ((long)height * width));
            h = checked((int)Math.Ceiling(height * beta / 32) * 32); w = checked((int)Math.Ceiling(width * beta / 32) * 32);
        }
        if (h <= 0 || w <= 0 || (long)h * w > maxPixels || h > 32768 || w > 32768)
            throw new EngineException(EngineError.InputLimitExceeded, "OXR resize cannot fit the declared pixel/shape bounds.", "image");
        return (h, w);
    }

    internal static void Patches(in ImageView image, int height, int width, Span<float> patches, Span<int> scratch, CancellationToken ct, OxrObserver? observer = null)
    {
        int gh = height / 16, gw = width / 16;
        if (height % 32 != 0 || width % 32 != 0 || patches.Length != gh * gw * 768 || scratch.Length < width * 3 + 2 * image.Width + 16)
            throw new ArgumentException("OXR patch workspace shape.");
        Span<int> row = scratch[..(width * 3)], xWeights = scratch[(width * 3)..];
        // Two-pass rounding: the horizontal result is clipped to byte before vertical filtering.
        for (int oy = 0; oy < height; oy++)
        {
            ct.ThrowIfCancellationRequested(); observer?.PreprocessRow(oy); ct.ThrowIfCancellationRequested(); row.Fill(1 << 21);
            Bounds(oy, image.Height, height, out int firstY, out int lastY, out double centerY, out double filterY);
            double sumY = Sum(firstY, lastY, centerY, filterY);
            for (int sy = firstY; sy < lastY; sy++)
            {
                int wy = (int)(Weight((sy - centerY + .5) / filterY) / sumY * (1 << 22) + .5);
                for (int ox = 0; ox < width; ox++)
                {
                    Bounds(ox, image.Width, width, out int firstX, out int lastX, out double centerX, out double filterX);
                    double sumX = Sum(firstX, lastX, centerX, filterX);
                    for (int sx = firstX; sx < lastX; sx++) xWeights[sx - firstX] = (int)(Weight((sx - centerX + .5) / filterX) / sumX * (1 << 22) + .5);
                    for (int c = 0; c < 3; c++)
                    {
                        int accumulator = 1 << 21;
                        for (int sx = firstX; sx < lastX; sx++) accumulator += image.Pixels[sy * image.StrideBytes + sx * image.BytesPerPixel + (image.Format == ImagePixelFormat.Gray8 ? 0 : c)] * xWeights[sx - firstX];
                        int pixel = Math.Clamp(accumulator >> 22, 0, 255);
                        row[ox * 3 + c] += wy * pixel;
                    }
                }
            }
            for (int ox = 0; ox < width; ox++)
            {
                int py = oy / 16, px = ox / 16;
                int group = (py / 2 * (gw / 2) + px / 2) * 4 + py % 2 * 2 + px % 2;
                for (int c = 0; c < 3; c++)
                {
                    byte value = (byte)Math.Clamp(row[ox * 3 + c] >> 22, 0, 255);
                    // Transformers' PIL processor multiplies by the Python F64 rescale
                    // factor, then casts to F32 before the F32 normalization steps.
                    patches[group * 768 + c * 256 + oy % 16 * 16 + ox % 16] = ((float)(value * (1d / 255d)) - .5f) / .5f;
                }
            }
        }
        ct.ThrowIfCancellationRequested();
    }
    private static void Bounds(int output, int source, int target, out int first, out int last, out double center, out double scale)
    {
        double ratio = (double)source / target; scale = Math.Max(1, ratio); center = (output + .5) * ratio;
        first = Math.Max(0, (int)(center - scale + .5)); last = Math.Min(source, (int)(center + scale + .5));
    }
    private static double Weight(double x) => Math.Max(0, 1 - Math.Abs(x));
    private static double Sum(int first, int last, double center, double scale)
    { double sum = 0; for (int x = first; x < last; x++) sum += Weight((x - center + .5) / scale); return sum; }

    internal static int WindowOrder(int gh, int gw, Span<int> order)
    {
        int height = gh / 2, width = gw / 2, count = 0;
        for (int wy = 0; wy < height; wy += 3) for (int wx = 0; wx < width; wx += 3)
            for (int y = wy; y < Math.Min(height, wy + 3); y++) for (int x = wx; x < Math.Min(width, wx + 3); x++) order[count++] = y * width + x;
        return count;
    }
    internal static void PositionCoordinates(int originalGroup, int member, int gridWidth, out int y, out int x)
    { y = originalGroup / (gridWidth / 2) * 2 + member / 2; x = originalGroup % (gridWidth / 2) * 2 + member % 2; }
    internal static float Bicubic(ReadOnlySpan<float> positions, int y, int x, int targetHeight, int targetWidth, int channel)
    {
        float fy = (float)((y + .5) * 32d / targetHeight - .5), fx = (float)((x + .5) * 32d / targetWidth - .5);
        int sy = (int)MathF.Floor(fy), sx = (int)MathF.Floor(fx); fy -= sy; fx -= sx;
        float sum = 0;
        for (int j = -1; j <= 2; j++)
        {
            float horizontal = 0;
            for (int i = -1; i <= 2; i++) horizontal += positions[(Math.Clamp(sy + j, 0, 31) * 32 + Math.Clamp(sx + i, 0, 31)) * 1152 + channel] * Cubic(i - fx);
            sum += horizontal * Cubic(j - fy);
        }
        return sum;
    }
    private static float Cubic(float x)
    { x = MathF.Abs(x); const float a = -.75f; return x <= 1 ? ((a + 2) * x - (a + 3)) * x * x + 1 : x < 2 ? ((a * x - 5 * a) * x + 8 * a) * x - 4 * a : 0; }
}
