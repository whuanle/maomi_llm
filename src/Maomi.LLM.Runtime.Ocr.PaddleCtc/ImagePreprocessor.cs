using System.Runtime.CompilerServices;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

// ResizeBgr/Coeff adapt OpenCV 5.1.0 CV_8U INTER_LINEAR semantics.
// Copyright/conditions/disclaimer: Notices/OpenCV-resize-NOTICE.txt;
// repository license: Notices/OpenCV-Apache-2.0.txt. Exact upstream source is
// pinned under tools/model-eval/reference/opencv-5.1.0; no native dependency.
internal static class ImagePreprocessor
{
    internal static int RecognitionWidth(in ImageView image)
    {
        image.Validate();
        int width = checked((image.Width * 48 + image.Height - 1) / image.Height);
        if (width > 320) throw new EngineException(EngineError.InputLimitExceeded, "Recognition aspect width exceeds 320 pixels.", "image");
        return width;
    }
    private readonly record struct Column(int Left, int Right, int A, int B);

    // OpenCV INTER_LINEAR CV_8U: 11-bit coefficients (nearest-even), integer horizontal
    // sums and the specialized two-stage vertical descaling. Float bilinear differs at ties.
    internal static void ResizeBgr(in ImageView image, int width, int height, Span<byte> output, CancellationToken ct = default, IImagePreprocessCheckpoint? checkpoint = null)
    {
        image.Validate();
        if (width <= 0 || height <= 0 || width > 640 || height > 640 || output.Length != checked(width * height * 3)) throw new ArgumentException("Resize output shape.");
        ct.ThrowIfCancellationRequested();
        // All rows share the same horizontal mapping. At most 640 * 16 bytes.
        Span<Column> columns = stackalloc Column[width];
        int bp = image.BytesPerPixel;
        for (int x = 0; x < width; x++)
        {
            Coeff(x, image.Width, width, out int sx, out int a0, out int a1);
            columns[x] = new(sx * bp, Math.Min(sx + 1, image.Width - 1) * bp, a0, a1);
        }
        for (int y = 0; y < height; y++)
        {
            checkpoint?.Row(y);
            ct.ThrowIfCancellationRequested();
            Coeff(y, image.Height, height, out int sy, out int b0, out int b1, false);
            int sy1 = Math.Clamp(sy + 1, 0, image.Height - 1); sy = Math.Clamp(sy, 0, image.Height - 1);
            var top = image.Pixels[(sy * image.StrideBytes)..];
            var bottom = image.Pixels[(sy1 * image.StrideBytes)..];
            int dst = y * width * 3;
            for (int x = 0; x < width; x++, dst += 3)
            {
                ref readonly var col = ref columns[x];
                byte red = Interpolate(top, bottom, in col, 0, b0, b1);
                output[dst + 2] = red;
                output[dst + 1] = bp == 1 ? red : Interpolate(top, bottom, in col, 1, b0, b1);
                output[dst] = bp == 1 ? red : Interpolate(top, bottom, in col, 2, b0, b1);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte Interpolate(ReadOnlySpan<byte> top, ReadOnlySpan<byte> bottom, in Column col,
        int channel, int b0, int b1)
    {
        int h0 = top[col.Left + channel] * col.A + top[col.Right + channel] * col.B;
        int h1 = bottom[col.Left + channel] * col.A + bottom[col.Right + channel] * col.B;
        return (byte)((((b0 * (h0 >> 4)) >> 16) + ((b1 * (h1 >> 4)) >> 16) + 2) >> 2);
    }

    private static void Coeff(int d, int source, int target, out int s, out int first, out int second, bool clamp = true)
    {
        float f = (float)((d + .5) * ((double)source / target) - .5);
        s = (int)MathF.Floor(f); f -= s;
        if (clamp && s < 0) { s = 0; f = 0; }
        if (clamp && s >= source - 1) { s = source - 1; f = 0; }
        first = (int)MathF.Round((1f - f) * 2048f, MidpointRounding.ToEven);
        second = (int)MathF.Round(f * 2048f, MidpointRounding.ToEven);
    }
    internal static void Recognition(in ImageView image, Span<byte> resized, Span<float> input, CancellationToken ct, IImagePreprocessCheckpoint? checkpoint = null)
    {
        int width = RecognitionWidth(in image);
        if (input.Length != 3 * 48 * 320 || resized.Length < width * 48 * 3) throw new ArgumentException("Recognition workspace shape.");
        var pixels = resized[..(width * 48 * 3)]; ResizeBgr(in image, width, 48, pixels, ct, checkpoint);
        const int plane = 48 * 320;
        Span<float> normalized = stackalloc float[256];
        for (int i = 0; i < normalized.Length; i++) normalized[i] = (i / 255f - .5f) / .5f;
        if (width < 320) input.Clear();
        for (int y = 0; y < 48; y++)
        {
            ct.ThrowIfCancellationRequested();
            int src = y * width * 3;
            for (int x = 0; x < width; x++, src += 3)
            {
                int dst = y * 320 + x;
                input[dst] = normalized[pixels[src]];
                input[dst + plane] = normalized[pixels[src + 1]];
                input[dst + 2 * plane] = normalized[pixels[src + 2]];
            }
        }
    }
}
internal interface IImagePreprocessCheckpoint { void Row(int row); }


