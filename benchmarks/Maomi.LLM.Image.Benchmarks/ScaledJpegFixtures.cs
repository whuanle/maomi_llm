using SkiaSharp;

internal static class ScaledJpegFixtures
{
    // Assemble native-resolution crops so the large JPEGs retain fine detail.
    internal static int Run(string source, string destination)
    {
        const int tileWidth = 240, tileHeight = 180;
        string[] photos = Directory.EnumerateFiles(source, "*.jpg", SearchOption.AllDirectories)
            .OrderBy(p => p, StringComparer.OrdinalIgnoreCase).ToArray();
        if (photos.Length == 0)
            throw new InvalidDataException("No JPEG source images.");
        new Random(474).Shuffle(photos);
        foreach (var (width, height) in new[] { (1920, 1080), (2560, 1440), (3840, 2160) })
        {
            string folder = Path.Combine(destination, $"{width}x{height}");
            Directory.CreateDirectory(folder);
            int next = 0;
            for (int i = 0; i < 12; i++)
            {
                using var bitmap = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Opaque);
                using var canvas = new SKCanvas(bitmap);
                for (int y = 0; y < height; y += tileHeight)
                for (int x = 0; x < width; x += tileWidth)
                {
                    for (int tries = 0; ; tries++)
                    {
                        if (tries == photos.Length)
                            throw new InvalidDataException("No source tiles large enough.");
                        using var tile = SKBitmap.Decode(photos[next++ % photos.Length]);
                        if (tile is null || tile.Width < tileWidth || tile.Height < tileHeight)
                            continue;
                        int left = (tile.Width - tileWidth) / 2;
                        int top = (tile.Height - tileHeight) / 2;
                        canvas.DrawBitmap(tile, SKRect.Create(left, top, tileWidth, tileHeight),
                            SKRect.Create(x, y, tileWidth, tileHeight), SKSamplingOptions.Default);
                        break;
                    }
                }
                using var image = SKImage.FromBitmap(bitmap);
                using var jpeg = image.Encode(SKEncodedImageFormat.Jpeg, 90);
                using var file = File.Create(Path.Combine(folder, $"{i:D2}.jpg"));
                jpeg.SaveTo(file);
            }
            Console.WriteLine(folder);
        }
        return 0;
    }
}
