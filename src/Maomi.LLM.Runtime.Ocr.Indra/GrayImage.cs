namespace Maomi.LLM.Runtime.Models.Ocr.Indra;

internal readonly record struct Region(float Left, float Top, float Right, float Bottom, float Score = 1);

internal sealed class GrayImage
{
    internal readonly int Width, Height;
    private readonly byte[] _pixels;

    internal GrayImage(in ImageView image, CancellationToken ct)
    {
        image.Validate();
        ct.ThrowIfCancellationRequested();
        Width = image.Width;
        Height = image.Height;
        _pixels = new byte[Width * Height];
        for (int y = 0; y < Height; y++)
        {
            ct.ThrowIfCancellationRequested();
            var src = image.Pixels.Slice(y * image.StrideBytes, Width * image.BytesPerPixel);
            var dst = _pixels.AsSpan(y * Width, Width);
            if (image.Format == ImagePixelFormat.Gray8) src.CopyTo(dst);
            else for (int x = 0; x < Width; x++)
                dst[x] = (byte)((4899 * src[3*x] + 9617 * src[3*x+1] + 1868 * src[3*x+2] + 8192) >> 14);
        }
    }

    // A caller's line image may include whitespace. The recognizer needs an ink box.
    internal Region? FindInk(CancellationToken ct)
    {
        Span<int> histogram = stackalloc int[256];
        histogram.Clear();
        foreach (byte p in _pixels) histogram[p]++;
        int median = Percentile(histogram, _pixels.Length / 2);
        int low = Percentile(histogram, 0), high = Percentile(histogram, _pixels.Length - 1);
        if (high - low < 8) return null;
        bool dark = high - median > median - low;
        int threshold = (low + high) / 2;
        int left = Width, right = 0, top = Height, bottom = 0;
        for (int y = 0; y < Height; y++)
        {
            ct.ThrowIfCancellationRequested();
            for (int x = 0; x < Width; x++)
            {
                int p = _pixels[y * Width + x];
                if (dark ? p <= threshold : p > threshold) continue;
                left = Math.Min(left, x);
                right = Math.Max(right, x + 1);
                top = Math.Min(top, y);
                bottom = y + 1;
            }
        }
        return right > left ? new Region(left, top, right, bottom) : null;
    }

    private static int Percentile(ReadOnlySpan<int> histogram, int rank)
    {
        for (int i = 0; i < histogram.Length; i++)
            if ((rank -= histogram[i]) < 0) return i;
        return 255;
    }

    internal bool IsDark(Region box)
    {
        Span<int> histogram = stackalloc int[256];
        histogram.Clear();
        int n = 0;
        for (int y = (int)box.Top; y <= (int)box.Bottom && y < Height; y++)
        for (int x = (int)box.Left; x <= (int)box.Right && x < Width; x++)
        {
            histogram[_pixels[y * Width + x]]++;
            n++;
        }
        int median = Percentile(histogram, n / 2);
        return Percentile(histogram, (int)(.98 * n)) - median >
            2 * (median - Percentile(histogram, (int)(.02 * n))) + 8;
    }

    internal Map Crop(Workspace work, Region box, bool dark, int window, out int validWidth)
    {
        double h = Math.Max(1, box.Bottom - box.Top);
        double pad = (window * 1.4 - 1) / 2;
        int left = (int)Math.Floor(box.Left - .3 * h), right = (int)Math.Ceiling(box.Right + .3 * h);
        int top = (int)Math.Floor(box.Top - pad * h), bottom = (int)Math.Ceiling(box.Bottom + pad * h);
        int height = 32 * window;
        validWidth = Math.Clamp((int)Math.Round((right - left) * (double)height / (bottom - top)), 8, 4096);
        var crop = work.Map(1, height, Math.Max(32, (validWidth + 7) & ~7));
        Resize(crop, left, top, right - left, bottom - top, validWidth, height, dark, work.Token);
        return crop;
    }

    internal Map Page(Workspace work, out double scale)
    {
        scale = 1024d / Math.Max(Width, Height);
        int w = Math.Max(1, (int)Math.Round(Width * scale)), h = Math.Max(1, (int)Math.Round(Height * scale));
        var map = work.Map(1, (h + 31) & ~31, (w + 31) & ~31);
        Resize(map, 0, 0, Width, Height, w, h, false, work.Token);
        return map;
    }

    private int Pixel(int x, int y, bool dark)
        => (uint)x < Width && (uint)y < Height ? _pixels[y * Width + x] : dark ? 0 : 255;

    // Sample the virtual padded crop directly, avoiding a potentially large intermediate image.
    private void Resize(Map map, int left, int top, int w, int h, int nw, int nh, bool dark, CancellationToken ct)
    {
        var output = map.Data;
        output.Clear();
        double dx = (double)w / nw, dy = (double)h / nh;
        for (int y = 0; y < nh; y++)
        {
            ct.ThrowIfCancellationRequested();
            for (int x = 0; x < nw; x++)
            {
                double value;
                if (dy > 1 || dy == 1 && dx > 1)
                {
                    double x0 = left + x * dx, y0 = top + y * dy;
                    double x1 = x0 + dx, y1 = y0 + dy;
                    double sum = 0;
                    for (int j = (int)Math.Floor(y0); j < y1; j++)
                    for (int i = (int)Math.Floor(x0); i < x1; i++)
                        sum += Pixel(i, j, dark) * (Math.Min(i+1, x1) - Math.Max(i, x0))
                            * (Math.Min(j+1, y1) - Math.Max(j, y0));
                    value = sum / (dx * dy);
                }
                else
                {
                    double fx = Math.Clamp((x + .5) * dx - .5, 0, w - 1);
                    double fy = Math.Clamp((y + .5) * dy - .5, 0, h - 1);
                    int i = (int)fx, j = (int)fy;
                    fx -= i;
                    fy -= j;
                    i += left;
                    j += top;
                    value = (1-fy) * ((1-fx) * Pixel(i,j,dark) + fx * Pixel(i+1,j,dark))
                        + fy * ((1-fx) * Pixel(i,j+1,dark) + fx * Pixel(i+1,j+1,dark));
                }
                float gray = (float)Math.Round(value) / 255;
                output[y * map.Width + x] = dark ? gray : 1 - gray;
            }
        }
    }
}
