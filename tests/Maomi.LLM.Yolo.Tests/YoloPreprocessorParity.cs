using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class YoloPreprocessorParity
{
    public static void Run()
    {
        var processor = new YoloPreprocessor();
        var random = new Random(260912);
        foreach (var (width, height, target) in new[]
        {
            (5, 7, 31), (6, 5, 17), (7, 9, 33), (8, 7, 8), (17, 13, 17),
            (31, 17, 32), (37, 29, 31), (34, 26, 17), (51, 39, 17),
            (256, 1, 256), (123, 149, 73), (127, 113, 126), (113, 127, 126),
            (320, 319, 640), (640, 480, 640), (1280, 720, 640), (1920, 1080, 640),
            (1919, 1079, 640), (4096, 1, 639), (4096, 3, 8),
        })
        {
            int stride = width * 3 + 7;
            var pixels = new byte[(height - 1) * stride + width * 3];
            random.NextBytes(pixels);
            if (width == 256 && height == 1)
                for (int i = 0; i < 256; i++)
                    pixels[i * 3] = (byte)i;

            var image = new YoloImage(pixels, width, height, stride);
            int plane = target * target;
            float[] values = new float[plane * 3 + 2];
            values.AsSpan().Fill(-1);
            var layout = processor.Prepare(in image, target, values.AsSpan(1, plane * 3), default);
            if (values[0] != -1 || values[^1] != -1)
                throw new InvalidOperationException("YOLO tensor guard overwritten.");
            int w = Math.Max(1, (int)Math.Round(width * layout.Scale));
            int h = Math.Max(1, (int)Math.Round(height * layout.Scale));
            for (int row = 0; row < target; row++)
            for (int column = 0; column < target; column++)
            {
                int x = column - layout.PadLeft;
                int y = row - layout.PadTop;
                bool padding = x < 0 || y < 0 || x >= w || y >= h;
                for (int c = 0; c < 3; c++)
                {
                    int sample = padding ? 114 : Scalar(in image, x, y, w, h, c);
                    var expected = (float)(sample * (1d / 255d));
                    if (values[1 + c * plane + row * target + column] != expected)
                        throw new InvalidOperationException(
                            $"YOLO input {width}x{height} -> {target}, ({column},{row}) channel {c}.");
                }
            }
        }
    }

    // Scalar OpenCV-compatible 11-bit weights. Horizontal coordinates clamp before
    // calculating the fractional weight. Vertical indices clamp after weight calculation.
    private static int Scalar(in YoloImage image, int x, int y, int width, int height, int channel)
    {
        float tx = Math.Clamp((float)((x + 0.5) * (image.Width / (double)width) - 0.5),
            0, image.Width - 1);
        float ty = (float)((y + 0.5) * (image.Height / (double)height) - 0.5);
        int ix = (int)tx, iy = (int)MathF.Floor(ty);
        float dx = tx - ix, dy = ty - iy;
        int left = ix * 3 + channel, right = Math.Min(ix + 1, image.Width - 1) * 3 + channel;
        int sum = 0;
        for (int j = 0; j < 2; j++)
        {
            int baseIndex = Math.Clamp(iy + j, 0, image.Height - 1) * image.StrideBytes;
            int horizontal = image.Pixels[baseIndex + left] * (int)MathF.Round((1 - dx) * 2048) +
                image.Pixels[baseIndex + right] * (int)MathF.Round(dx * 2048);
            int weight = (int)MathF.Round((j == 0 ? 1 - dy : dy) * 2048);
            sum += weight * (horizontal >> 4) >> 16;
        }
        return (sum + 2) >> 2;
    }
}
