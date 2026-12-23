using Maomi.LLM.Image;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class ImageConversionTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("all-pixel-format-conversion-pairs", AllPairs),
        new("pixel-conversion-stride-padding-and-tail", Strides),
        new("pixel-conversion-alpha-and-guards", AlphaAndGuards),
        new("pixel-conversion-opaque-four-to-three", OpaqueFourToThree),
        new("pixel-conversion-four-to-gray", FourToGray),
        new("pixel-conversion-packed-gray", PackedGray),
        new("pixel-conversion-warm-allocation", Allocation),
    ];

    private static readonly ImagePixelFormat[] Formats =
    [
        ImagePixelFormat.Gray8,
        ImagePixelFormat.Rgb24,
        ImagePixelFormat.Bgr24,
        ImagePixelFormat.Rgba32,
        ImagePixelFormat.Bgra32,
        ImagePixelFormat.Argb32,
        ImagePixelFormat.Abgr32,
    ];

    private static void AllPairs(TestContext _)
    {
        foreach (ImagePixelFormat sourceFormat in Formats)
        foreach (ImagePixelFormat destinationFormat in Formats)
        {
            byte[] source = BuildPacked(17, sourceFormat);
            var view = new ImageView(source, 17, 1, source.Length, sourceFormat);
            ImageBuffer converted = ImageConverter.Convert(in view, destinationFormat,
                new(240, 128, 16));
            byte[] expected = BuildExpected(17, sourceFormat, destinationFormat,
                new(240, 128, 16));
            AssertEx.True(converted.Pixels.Span.SequenceEqual(expected),
                $"{sourceFormat} to {destinationFormat} mismatch.");
            AssertEx.Equal(17, converted.Width);
            AssertEx.Equal(1, converted.Height);
            AssertEx.Equal(destinationFormat, converted.Format);
        }

        var ocrImage = new Maomi.LLM.Runtime.Models.Ocr.ImageView(
            new byte[] { 10, 20, 30 }, 1, 1, 3,
            Maomi.LLM.Runtime.Models.Ocr.ImagePixelFormat.Rgb24);
        ImageBuffer bridge = Maomi.LLM.Runtime.Models.Ocr.OcrImageViewExtensions.ConvertTo(
            in ocrImage, ImagePixelFormat.Argb32);
        AssertEx.True(bridge.Pixels.Span.SequenceEqual(new byte[] { 255, 10, 20, 30 }),
            "OCR conversion bridge.");
    }

    private static void Strides(TestContext _)
    {
        const int width = 11;
        int sourceStride = width * 4 + 7;
        int destinationStride = width * 3 + 9;
        byte[] backing = Enumerable.Repeat((byte)0xCC, sourceStride * 2 - 1).ToArray();
        BuildPacked(width, ImagePixelFormat.Rgba32).AsSpan(0, width * 4)
            .CopyTo(backing.AsSpan(0, width * 4));
        BuildPacked(width, ImagePixelFormat.Rgba32).AsSpan(0, width * 4)
            .CopyTo(backing.AsSpan(sourceStride, width * 4));
        byte[] destination = Enumerable.Repeat((byte)0xD5, destinationStride * 2 - 1).ToArray();
        var source = new ImageView(backing, width, 2, sourceStride, ImagePixelFormat.Rgba32);
        ImageConverter.Convert(in source, destination, destinationStride, ImagePixelFormat.Bgr24);
        byte[] expected = BuildExpected(width, ImagePixelFormat.Rgba32, ImagePixelFormat.Bgr24,
            default);
        AssertEx.True(destination.AsSpan(0, width * 3).SequenceEqual(expected), "First output row.");
        AssertEx.True(destination.AsSpan(destinationStride, width * 3).SequenceEqual(expected),
            "Second output row.");
        AssertEx.True(destination.AsSpan(width * 3, destinationStride - width * 3)
            .SequenceEqual(Enumerable.Repeat((byte)0xD5, destinationStride - width * 3).ToArray()),
            "First row padding changed.");
        AssertEx.True(destination.AsSpan(destinationStride + width * 3)
            .SequenceEqual(Enumerable.Repeat((byte)0xD5,
                destinationStride - 1 - width * 3).ToArray()), "Final padding changed.");
    }

    private static void AlphaAndGuards(TestContext _)
    {
        byte[] sourceBytes = [100, 120, 140, 128];
        var source = new ImageView(sourceBytes, 1, 1, 4, ImagePixelFormat.Rgba32);
        byte[] black = new byte[3];
        ImageConverter.Convert(in source, black, 3, ImagePixelFormat.Rgb24);
        AssertEx.True(black.SequenceEqual(new byte[] { 50, 60, 70 }), "Default black alpha composite.");
        byte[] white = new byte[3];
        ImageConverter.Convert(in source, white, 3, ImagePixelFormat.Rgb24,
            new(255, 255, 255));
        AssertEx.True(white.SequenceEqual(new byte[] { 177, 187, 197 }),
            "White alpha composite.");
        AssertEx.Throws<ArgumentException>(() =>
        {
            var overlap = new ImageView(black, 1, 1, 3, ImagePixelFormat.Rgb24);
            ImageConverter.Convert(in overlap, black, 3, ImagePixelFormat.Rgb24);
        });
        byte[] output = [8, 9, 10];
        AssertEx.Throws<OperationCanceledException>(() =>
        {
            var cancelledView = new ImageView(sourceBytes, 1, 1, 4, ImagePixelFormat.Rgba32);
            ImageConverter.Convert(in cancelledView, output, 3, ImagePixelFormat.Rgb24,
                default, new CancellationToken(true));
        });
        AssertEx.True(output.SequenceEqual(new byte[] { 8, 9, 10 }), "Cancellation wrote output.");
        AssertEx.Equal(36, ImageConverter.PackedByteCount(3, 4, ImagePixelFormat.Rgb24));
        AssertEx.Equal(6, ImageConverter.RequiredStride(2, ImagePixelFormat.Rgb24));
    }

    private static void OpaqueFourToThree(TestContext _)
    {
        ImagePixelFormat[] sourceFormats = [ImagePixelFormat.Rgba32, ImagePixelFormat.Bgra32,
            ImagePixelFormat.Argb32, ImagePixelFormat.Abgr32];
        ImagePixelFormat[] destinationFormats = [ImagePixelFormat.Rgb24, ImagePixelFormat.Bgr24];
        foreach (int width in new[] { 4, 5, 7, 8, 9, 16, 17, 32, 34, 35, 36, 64, 66, 67, 101 })
        foreach (ImagePixelFormat sourceFormat in sourceFormats)
        foreach (ImagePixelFormat destinationFormat in destinationFormats)
        {
            byte[] source = new byte[width * 4];
            byte[] expected = new byte[width * 3];
            for (int x = 0; x < width; x++)
            {
                byte red = (byte)(x * 17 + 10);
                byte green = (byte)(x * 11 + 30);
                byte blue = (byte)(x * 7 + 50);
                Write(source.AsSpan(x * 4), sourceFormat, red, green, blue, 255);
                Write(expected.AsSpan(x * 3), destinationFormat, red, green, blue, 255);
            }

            var view = new ImageView(source, width, 1, source.Length, sourceFormat);
            byte[] actual = new byte[expected.Length + 2];
            actual[0] = actual[^1] = 0xcc;
            ImageConverter.Convert(in view, actual.AsSpan(1, expected.Length), width * 3, destinationFormat);
            AssertEx.True(actual[0] == 0xcc && actual[^1] == 0xcc &&
                actual.AsSpan(1, expected.Length).SequenceEqual(expected),
                $"Opaque {sourceFormat} to {destinationFormat}, width {width}.");

            if (width < 35)
                continue;

            // Put a transparent pixel near the end of the last full SIMD block.
            int index = ((width - 3) / 32) * 32 - 1;
            Write(source.AsSpan(index * 4), sourceFormat, 10, 11, 12, 0);
            Write(expected.AsSpan(index * 3), destinationFormat, 17, 19, 23, 255);
            ImageConverter.Convert(in view, actual.AsSpan(1, expected.Length), width * 3,
                destinationFormat, new(17, 19, 23));
            AssertEx.True(actual[0] == 0xcc && actual[^1] == 0xcc &&
                actual.AsSpan(1, expected.Length).SequenceEqual(expected),
                $"Late alpha {sourceFormat} to {destinationFormat}, width {width}.");
        }
    }

    private static void Allocation(TestContext _)
    {
        const int width = 257;
        byte[] sourceBytes = BuildPacked(width, ImagePixelFormat.Rgba32);
        byte[] output = new byte[width * 4];
        var source = new ImageView(sourceBytes, width, 1, sourceBytes.Length,
            ImagePixelFormat.Rgba32);
        ImageConverter.Convert(in source, output, output.Length, ImagePixelFormat.Abgr32);
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int index = 0; index < 10; index++)
            ImageConverter.Convert(in source, output, output.Length, ImagePixelFormat.Abgr32);
        AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
    }

    private static void PackedGray(TestContext _)
    {
        var random = new Random(7183);
        foreach (int width in new[] { 1, 7, 8, 9, 15, 16, 17, 257 })
        foreach (var format in new[] { ImagePixelFormat.Rgb24, ImagePixelFormat.Bgr24 })
        {
            int stride = width * 3 + 5;
            var input = new byte[3 * stride - 5];
            random.NextBytes(input);
            input.AsSpan(0, 3).Clear();
            input.AsSpan(input.Length - 3).Fill(255);
            var image = new ImageView(input, width, 3, stride, format);
            var output = Enumerable.Repeat((byte)0xcd, (width + 2) * 3).ToArray();
            var expected = output.ToArray();
            for (int y = 0; y < 3; y++)
            for (int x = 0; x < width; x++)
            {
                int index = y * stride + x * 3;
                int r = input[index + (format == ImagePixelFormat.Rgb24 ? 0 : 2)];
                int g = input[index + 1];
                int b = input[index + (format == ImagePixelFormat.Rgb24 ? 2 : 0)];
                expected[1 + y * (width + 2) + x] = (byte)((r * 77 + g * 150 + b * 29 + 128) >> 8);
            }
            ImageConverter.Convert(in image, output.AsSpan(1), width + 2, ImagePixelFormat.Gray8);
            AssertEx.True(output.SequenceEqual(expected), $"Packed gray {format}, width={width}.");
        }
    }

    private static void FourToGray(TestContext _)
    {
        ImagePixelFormat[] sourceFormats = [ImagePixelFormat.Rgba32, ImagePixelFormat.Bgra32,
            ImagePixelFormat.Argb32, ImagePixelFormat.Abgr32];
        foreach (int width in new[] { 1, 3, 4, 5, 7, 8, 9, 16, 17 })
        foreach (ImagePixelFormat sourceFormat in sourceFormats)
        foreach (byte alpha in new byte[] { 255, 254 })
        {
            byte[] source = new byte[width * 4];
            byte[] expected = new byte[width];
            for (int x = 0; x < width; x++)
            {
                byte red = (byte)(x * 17 + 10);
                byte green = (byte)(x * 11 + 30);
                byte blue = (byte)(x * 7 + 50);
                Write(source.AsSpan(x * 4), sourceFormat, red, green, blue, alpha);
            }

            var view = new ImageView(source, width, 1, source.Length, sourceFormat);
            byte[] actual = new byte[width];
            ImageConverter.Convert(in view, actual, width, ImagePixelFormat.Gray8);
            for (int x = 0; x < width; x++)
            {
                if (alpha != 255)
                {
                    byte red = (byte)(x * 17 + 10);
                    byte green = (byte)(x * 11 + 30);
                    byte blue = (byte)(x * 7 + 50);
                    red = Composite(red, 0, alpha);
                    green = Composite(green, 0, alpha);
                    blue = Composite(blue, 0, alpha);
                    expected[x] = (byte)((red * 77 + green * 150 + blue * 29 + 128) >> 8);
                }
                else
                {
                    byte red = (byte)(x * 17 + 10);
                    byte green = (byte)(x * 11 + 30);
                    byte blue = (byte)(x * 7 + 50);
                    expected[x] = (byte)((red * 77 + green * 150 + blue * 29 + 128) >> 8);
                }
            }

            AssertEx.True(actual.SequenceEqual(expected),
                $"{sourceFormat} to Gray8, width {width}, alpha {alpha}.");
        }

        foreach (ImagePixelFormat sourceFormat in sourceFormats)
        {
            const int width = 9;
            byte[] source = new byte[width * 2 * 4];
            byte[] expected = new byte[width * 2];
            for (int y = 0; y < 2; y++)
            for (int x = 0; x < width; x++)
            {
                byte red = (byte)(x * 17 + 10);
                byte green = (byte)(x * 11 + 30);
                byte blue = (byte)(x * 7 + 50);
                byte alpha = y == 0 ? (byte)255 : (byte)254;
                Write(source.AsSpan((y * width + x) * 4), sourceFormat,
                    red, green, blue, alpha);
                if (alpha != 255)
                {
                    red = Composite(red, 0, alpha);
                    green = Composite(green, 0, alpha);
                    blue = Composite(blue, 0, alpha);
                }
                expected[y * width + x] =
                    (byte)((red * 77 + green * 150 + blue * 29 + 128) >> 8);
            }

            var view = new ImageView(source, width, 2, width * 4, sourceFormat);
            byte[] actual = new byte[expected.Length];
            ImageConverter.Convert(in view, actual, width, ImagePixelFormat.Gray8);
            AssertEx.True(actual.SequenceEqual(expected),
                $"{sourceFormat} opaque-first-row to Gray8 fallback.");
        }
    }

    private static byte[] BuildPacked(int width, ImagePixelFormat format)
    {
        byte[] result = new byte[width * format.BytesPerPixel()];
        for (int x = 0; x < width; x++)
        {
            byte red = (byte)(x * 17 + 10);
            byte green = (byte)(x * 11 + 30);
            byte blue = (byte)(x * 7 + 50);
            byte alpha = (byte)(x * 13 + 20);
            Write(result.AsSpan(x * format.BytesPerPixel()), format, red, green, blue, alpha);
        }
        return result;
    }

    private static byte[] BuildExpected(int width, ImagePixelFormat sourceFormat,
        ImagePixelFormat destinationFormat, ImageConversionOptions options)
    {
        byte[] result = new byte[width * destinationFormat.BytesPerPixel()];
        bool sourceAlpha = IsAlpha(sourceFormat);
        for (int x = 0; x < width; x++)
        {
            byte red = (byte)(x * 17 + 10);
            byte green = (byte)(x * 11 + 30);
            byte blue = (byte)(x * 7 + 50);
            byte alpha = sourceAlpha ? (byte)(x * 13 + 20) : (byte)255;
            if (sourceFormat == ImagePixelFormat.Gray8)
                red = green = blue = (byte)((red * 77 + green * 150 + blue * 29 + 128) >> 8);
            if (IsAlpha(sourceFormat) && !IsAlpha(destinationFormat))
            {
                red = Composite(red, options.BackgroundRed, alpha);
                green = Composite(green, options.BackgroundGreen, alpha);
                blue = Composite(blue, options.BackgroundBlue, alpha);
            }
            Write(result.AsSpan(x * destinationFormat.BytesPerPixel()), destinationFormat,
                red, green, blue, alpha);
        }
        return result;
    }

    private static void Write(Span<byte> output, ImagePixelFormat format, byte red, byte green,
        byte blue, byte alpha)
    {
        switch (format)
        {
            case ImagePixelFormat.Gray8:
                output[0] = (byte)((red * 77 + green * 150 + blue * 29 + 128) >> 8);
                break;
            case ImagePixelFormat.Rgb24:
                output[0] = red; output[1] = green; output[2] = blue; break;
            case ImagePixelFormat.Bgr24:
                output[0] = blue; output[1] = green; output[2] = red; break;
            case ImagePixelFormat.Rgba32:
                output[0] = red; output[1] = green; output[2] = blue; output[3] = alpha; break;
            case ImagePixelFormat.Bgra32:
                output[0] = blue; output[1] = green; output[2] = red; output[3] = alpha; break;
            case ImagePixelFormat.Argb32:
                output[0] = alpha; output[1] = red; output[2] = green; output[3] = blue; break;
            case ImagePixelFormat.Abgr32:
                output[0] = alpha; output[1] = blue; output[2] = green; output[3] = red; break;
            default:
                throw new ArgumentOutOfRangeException(nameof(format));
        }
    }

    private static bool IsAlpha(ImagePixelFormat format) => format is ImagePixelFormat.Rgba32 or
        ImagePixelFormat.Bgra32 or ImagePixelFormat.Argb32 or ImagePixelFormat.Abgr32;

    private static byte Composite(byte color, byte background, byte alpha) =>
        (byte)((color * alpha + background * (255 - alpha) + 127) / 255);
}
