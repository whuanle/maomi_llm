using System.Globalization;
using System.Security.Cryptography;
using SkiaSharp;

internal static class Fixtures
{
    public static void Create(string coco, string rows, string output, string fontPath)
    {
        foreach (string folder in new[] { "yolo-native", "yolo-2", "yolo-4", "ocr-native", "ocr-large" })
            Directory.CreateDirectory(Path.Combine(output, folder));
        var images = Directory.GetFiles(Path.Combine(coco, "images", "train2017"), "*.jpg")
            .Order(StringComparer.Ordinal).ToArray();
        if (images.Length != 128)
            throw new InvalidDataException("Expected 128 COCO images.");
        foreach (int grid in new[] { 2, 4 })
        {
            // Keep native image pixels and add a centered neutral border per cell.
            int tile = 640;
            for (int start = 0; start < images.Length; start += grid * grid)
            {
                using var sheet = new SKBitmap(grid * tile, grid * tile, SKColorType.Rgba8888, SKAlphaType.Opaque);
                using var canvas = new SKCanvas(sheet);
                canvas.Clear(new SKColor(114, 114, 114));
                string name = Path.Combine(output, $"yolo-{grid}", $"{start:D3}");
                using var writer = new StreamWriter(name + ".txt");
                for (int j = 0; j < grid * grid; j++)
                {
                    string path = images[start + j];
                    string label = Path.Combine(coco, "labels", "train2017",
                        Path.GetFileNameWithoutExtension(path) + ".txt");
                    if (!File.Exists(label))
                    {
                        Console.WriteLine($"Skipping unpaired photo {Path.GetFileName(path)}");
                        continue;
                    }
                    using var photo = SKBitmap.Decode(path);
                    string single = Path.Combine(output, "yolo-native", Path.GetFileNameWithoutExtension(path));
                    if (grid == 2)
                        File.Copy(path, single + ".jpg", overwrite: true);
                    using var singleLabels = grid == 2 ? new StreamWriter(single + ".txt") : null;
                    if (photo.Width > tile || photo.Height > tile)
                        throw new InvalidDataException(path);
                    int x = j % grid * tile + (tile - photo.Width) / 2;
                    int y = j / grid * tile + (tile - photo.Height) / 2;
                    canvas.DrawBitmap(photo, x, y, SKSamplingOptions.Default);
                    foreach (string line in File.ReadLines(label).Where(l => !string.IsNullOrWhiteSpace(l)))
                    {
                        double[] v = line.Split(' ', StringSplitOptions.RemoveEmptyEntries)
                            .Select(f => double.Parse(f, CultureInfo.InvariantCulture)).ToArray();
                        if (v.Length != 5)
                            throw new InvalidDataException(label);
                        double left = x + (v[1] - v[3] / 2) * photo.Width;
                        double top = y + (v[2] - v[4] / 2) * photo.Height;
                        singleLabels?.WriteLine(FormattableString.Invariant(
                            $"{v[0]} {left - x} {top - y} {v[3] * photo.Width} {v[4] * photo.Height}"));
                        writer.WriteLine(FormattableString.Invariant(
                            $"{v[0]} {left} {top} {v[3] * photo.Width} {v[4] * photo.Height}"));
                    }
                }
                Save(sheet, name);
            }
        }

        using var face = SKTypeface.FromFile(fontPath) ?? throw new InvalidDataException(fontPath);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (string line in File.ReadLines(Path.Combine(rows, "rows.tsv")))
        {
            string[] columns = line.Split('\t');
            string text = columns[3];
            byte[] rgb = File.ReadAllBytes(Path.Combine(rows, columns[0] + ".rgb"));
            int w = int.Parse(columns[1]), h = int.Parse(columns[2]);
            if (rgb.Length != w * h * 3 || !Convert.ToHexString(SHA256.HashData(rgb))
                .Equals(columns[4], StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException(columns[0]);
            using var bitmap = new SKBitmap(w, h, SKColorType.Rgba8888, SKAlphaType.Opaque);
            for (int i = 0; i < w * h; i++)
                bitmap.SetPixel(i % w, i / w, new SKColor(rgb[i * 3], rgb[i * 3 + 1], rgb[i * 3 + 2]));
            Save(bitmap, Path.Combine(output, "ocr-native", columns[0]), text);
            if (!seen.Add(text))
                continue;
            foreach (int height in new[] { 96, 192 })
            {
                using var font = new SKFont(face, height * .72f);
                using var ink = new SKPaint { Color = SKColors.Black, IsAntialias = true };
                float width = font.MeasureText(text, out var bounds, ink);
                if (width > height * 6)
                {
                    font.Size *= height * 6 / width;
                    width = font.MeasureText(text, out bounds, ink);
                }
                int canvasWidth = ((int)Math.Ceiling(width + height * .28f) + 7) / 8 * 8;
                using var rendered = new SKBitmap(canvasWidth, height, SKColorType.Rgba8888, SKAlphaType.Opaque);
                using var draw = new SKCanvas(rendered);
                draw.Clear(SKColors.White);
                draw.DrawText(text, (canvasWidth - width) / 2, height / 2f - bounds.MidY,
                    SKTextAlign.Left, font, ink);
                Save(rendered, Path.Combine(output, "ocr-large", $"{height}-{seen.Count:D3}"), text);
            }
        }
    }

    // No right padding and no deliberately repeated pixels. This is a timing
    // control for the packed 1x1 path, not a recognition quality fixture.
    internal static void CreateFullWidthControl(string output)
    {
        Directory.CreateDirectory(output);
        var random = new Random(812);
        using var bitmap = new SKBitmap(320, 48, SKColorType.Rgba8888, SKAlphaType.Opaque);
        for (int image = 0; image < 96; image++)
        {
            for (int y = 0; y < bitmap.Height; y++)
            for (int x = 0; x < bitmap.Width; x++)
            {
                byte level = (byte)random.Next(256);
                bitmap.SetPixel(x, y, new SKColor(level, level, level));
            }
            Save(bitmap, Path.Combine(output, $"control-{image:D3}"));
        }
    }

    private static void Save(SKBitmap pixels, string name, string? reference = null)
    {
        using var image = SKImage.FromBitmap(pixels);
        using var jpeg = image.Encode(SKEncodedImageFormat.Jpeg, 90);
        using var file = File.Create(name + ".jpg");
        jpeg.SaveTo(file);
        if (reference != null)
            File.WriteAllText(name + ".txt", reference);
    }
}
