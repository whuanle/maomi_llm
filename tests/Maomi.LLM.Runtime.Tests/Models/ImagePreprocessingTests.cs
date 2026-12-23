using System.Runtime.InteropServices;
using Maomi.LLM.Image;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class ImagePreprocessingTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("resize-nearest-and-bilinear", ResizeModes),
        new("resize-nearest-packed-rows", NearestPackedRows),
        new("resize-stride-cancellation-and-allocation", ResizeGuards),
        new("resize-avx2-scalar-parity", ResizeVectorParity),
        new("resize-packed-row-boundaries", ResizePackedRowBoundaries),
        new("image-crop-pad-and-center-crop", GeometryTransforms),
        new("image-contain-and-letterbox", ContainAndLetterbox),
        new("letterbox-nchw-parity", LetterboxTensorParity),
        new("letterbox-nchw-guards-and-allocation", LetterboxTensorGuards),
        new("letterbox-nchw-opaque-and-late-alpha", LetterboxOpaqueAndLateAlpha),
        new("letterbox-nchw-planar-boundaries", LetterboxPlanarBoundaries),
        new("letterbox-integer-ratio-and-packed-tails", IntegerRatios),
        new("rgb-nchw-stride-and-vector-tails", RgbTensorBoundaries),
        new("chw-canonical-layout-and-normalization", ChwNormalization),
        new("chw-gray-avx2-tail-and-allocation", ChwGrayVectorTail),
        new("chw-all-formats-and-guards", ChwFormatsAndGuards),
    ];

    private static void ResizeModes(TestContext _)
    {
        byte[] gray = [0, 100];
        var source = new ImageView(gray, 2, 1, 2, ImagePixelFormat.Gray8);

        ImageBuffer nearest = ImageResizer.Resize(in source, 4, 1,
            ImageResizeMode.Nearest);
        AssertEx.True(nearest.Pixels.Span.SequenceEqual(new byte[] { 0, 0, 100, 100 }),
            "Nearest half-pixel mapping.");

        ImageBuffer bilinear = ImageResizer.Resize(in source, 4, 1,
            ImageResizeMode.Bilinear);
        AssertEx.True(bilinear.Pixels.Span.SequenceEqual(new byte[] { 0, 25, 75, 100 }),
            "Bilinear half-pixel mapping.");

        byte[] rgba = [
            255, 0, 0, 255, 0, 0, 255, 255,
            0, 255, 0, 0, 255, 255, 255, 64,
        ];
        var colorSource = new ImageView(rgba, 2, 2, 8, ImagePixelFormat.Rgba32);
        ImageBuffer downsampled = ImageResizer.Resize(in colorSource, 1, 1);
        AssertEx.True(downsampled.Pixels.Span.SequenceEqual(new byte[] { 128, 128, 128, 144 }),
            "Bilinear preserves all packed channels.");
    }

    private static void NearestPackedRows(TestContext _)
    {
        var random = new Random(4199);
        foreach (var format in Enum.GetValues<ImagePixelFormat>())
        foreach (var (w, h, targetW, targetH) in new[] { (1, 1, 19, 9), (17, 5, 31, 23), (29, 11, 7, 4) })
        {
            int step = format.BytesPerPixel();
            int stride = w * step + 5;
            int outputStride = targetW * step + 3;
            var pixels = new byte[(h - 1) * stride + w * step];
            random.NextBytes(pixels);
            var source = new ImageView(pixels, w, h, stride, format);
            var actual = Enumerable.Repeat((byte)0xcd, outputStride * targetH + 1).ToArray();
            var expected = actual.ToArray();
            for (int y = 0; y < targetH; y++)
            for (int x = 0; x < targetW; x++)
            {
                int sourceX = (2 * x + 1) * w / (2 * targetW);
                int sourceY = (2 * y + 1) * h / (2 * targetH);
                pixels.AsSpan(sourceY * stride + sourceX * step, step)
                    .CopyTo(expected.AsSpan(1 + y * outputStride + x * step));
            }
            ImageResizer.Resize(in source, actual.AsSpan(1), outputStride, targetW, targetH,
                ImageResizeMode.Nearest);
            AssertEx.True(actual.SequenceEqual(expected), $"Nearest {format} {w}x{h} with row padding.");
        }
    }

    private static void ResizeGuards(TestContext _)
    {
        byte[] sourcePixels = [1, 2, 3, 4, 5, 6];
        var source = new ImageView(sourcePixels, 2, 1, 6, ImagePixelFormat.Rgb24);
        byte[] destination = Enumerable.Repeat((byte)0xCC, 25).ToArray();
        ImageResizer.Resize(in source, destination, 10, 3, 2,
            ImageResizeMode.Bilinear);
        AssertEx.True(destination.AsSpan(9, 1).ToArray().All(value => value == 0xCC),
            "First stride tail.");
        AssertEx.True(destination.AsSpan(19, 1).ToArray().All(value => value == 0xCC),
            "Second stride tail.");

        ImageResizer.Resize(in source, destination, 10, 3, 2,
            ImageResizeMode.Nearest);
        long allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int iteration = 0; iteration < 10; iteration++)
            ImageResizer.Resize(in source, destination, 10, 3, 2,
                ImageResizeMode.Nearest);
        AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - allocatedBefore);
        ImageResizer.Resize(in source, destination, 10, 3, 2,
            ImageResizeMode.Bilinear);
        allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int iteration = 0; iteration < 10; iteration++)
            ImageResizer.Resize(in source, destination, 10, 3, 2,
                ImageResizeMode.Bilinear);
        AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - allocatedBefore);

        AssertEx.Throws<ArgumentException>(() =>
        {
            var overlap = new ImageView(destination, 2, 1, 10, ImagePixelFormat.Rgb24);
            ImageResizer.Resize(in overlap, destination, 6, 2, 1);
        });
        AssertEx.Throws<ArgumentOutOfRangeException>(() =>
        {
            var invalidSource = new ImageView(sourcePixels, 2, 1, 6, ImagePixelFormat.Rgb24);
            ImageResizer.Resize(in invalidSource, new byte[9], 9, 3, 1,
                (ImageResizeMode)99);
        });
        byte[] unchanged = (byte[])destination.Clone();
        AssertEx.Throws<OperationCanceledException>(() =>
        {
            var canceledSource = new ImageView(sourcePixels, 2, 1, 6, ImagePixelFormat.Rgb24);
            ImageResizer.Resize(in canceledSource, destination, 10, 3, 2,
                cancellationToken: new CancellationToken(true));
        });
        AssertEx.True(destination.SequenceEqual(unchanged), "Cancellation writes no pixels.");
    }

    private static void ResizeVectorParity(TestContext _)
    {
        Random random = new(7319);
        foreach (ImagePixelFormat format in Enum.GetValues<ImagePixelFormat>())
        {
            int step = format.BytesPerPixel();
            foreach ((int sourceWidth, int sourceHeight, int destinationWidth,
                int destinationHeight) in new[]
            {
                (7, 5, 4, 3), (8, 7, 11, 6), (4, 4, 17, 9), (19, 11, 1, 1),
                (1, 1, 9, 13), (2, 2, 9, 13), (3, 2, 17, 10),
                (13, 9, 6, 4), (17, 13, 3, 2),
            })
            {
                int stride = sourceWidth * step + 5;
                byte[] pixels = new byte[stride * sourceHeight];
                random.NextBytes(pixels);
                var source = new ImageView(pixels, sourceWidth, sourceHeight, stride, format);
                int destinationStride = destinationWidth * step + 3;
                byte[] actual = new byte[(destinationHeight - 1) * destinationStride +
                    destinationWidth * step];
                ImageResizer.Resize(in source, actual, destinationStride, destinationWidth,
                    destinationHeight);
                byte[] expected = ResizeScalar(in source, destinationWidth, destinationHeight);
                for (int y = 0; y < destinationHeight; y++)
                {
                    ReadOnlySpan<byte> actualRow = actual.AsSpan(y * destinationStride,
                        destinationWidth * step);
                    ReadOnlySpan<byte> expectedRow = expected.AsSpan(y * destinationWidth * step,
                        destinationWidth * step);
                    int mismatch = FirstDifference(actualRow, expectedRow);
                    AssertEx.True(mismatch < 0,
                        $"SIMD/scalar parity for {format} at {sourceWidth}x{sourceHeight} -> " +
                        $"{destinationWidth}x{destinationHeight}, row {y}, " +
                        $"column byte {(mismatch < 0 ? 0 : mismatch)}: " +
                        $"expected {(mismatch < 0 ? 0 : expectedRow[mismatch])}, " +
                        $"actual {(mismatch < 0 ? 0 : actualRow[mismatch])}.");
                }
            }
        }
    }

    private static void ResizePackedRowBoundaries(TestContext _)
    {
        var random = new Random(713);
        foreach (var format in new[] { ImagePixelFormat.Rgb24, ImagePixelFormat.Bgr24,
            ImagePixelFormat.Gray8 })
        foreach (int inputWidth in new[] { 1, 2, 3, 8, 17, 319, 641 })
        foreach (int width in new[] { 1, 2, 8, 9, 32, 639, 640 })
        {
            int step = format.BytesPerPixel();
            int stride = inputWidth * step;
            byte[] pixels = new byte[stride * 3];
            random.NextBytes(pixels);
            var source = new ImageView(pixels, inputWidth, 3, stride, format);
            byte[] expected = ResizeScalar(in source, width, 7);
            byte[] actual = new byte[expected.Length + 2];
            actual[0] = actual[^1] = 0xA5;
            ImageResizer.Resize(in source, actual.AsSpan(1, expected.Length), width * step, width, 7);
            AssertEx.True(actual.AsSpan(1, expected.Length).SequenceEqual(expected),
                $"Tightly packed {format} resize {inputWidth} -> {width}.");
            AssertEx.True(actual[0] == 0xA5 && actual[^1] == 0xA5, "Resize output guards.");
        }
    }

    private static void GeometryTransforms(TestContext _)
    {
        byte[] pixels = [
            1, 2, 3, 4, 5, 6, 7, 8,
            11, 12, 13, 14, 15, 16, 17, 18,
            21, 22, 23, 24, 25, 26, 27, 28,
        ];
        var source = new ImageView(pixels, 4, 3, 8, ImagePixelFormat.Gray8);
        ImageBuffer cropped = ImageProcessor.Crop(in source, 1, 1, 3, 2);
        AssertEx.True(cropped.Pixels.Span.SequenceEqual(new byte[]
            { 12, 13, 14, 22, 23, 24 }), "Crop uses source stride and coordinates.");

        ImageBuffer center = ImageProcessor.CenterCrop(in source, 2, 2);
        AssertEx.True(center.Pixels.Span.SequenceEqual(new byte[]
            { 2, 3, 12, 13 }), "Center crop uses deterministic floor offsets.");

        ImageBuffer padded = ImageProcessor.Pad(in source, 1, 2, 2, 1, 9);
        AssertEx.Equal(7, padded.Width);
        AssertEx.Equal(6, padded.Height);
        AssertEx.True(padded.Pixels.Span[..14].ToArray().All(value => value == 9),
            "Top padding rows.");
        AssertEx.True(padded.Pixels.Span.Slice(2 * 7 + 1, 4)
            .SequenceEqual(pixels.AsSpan(0, 4)), "Source copied after horizontal padding.");
        AssertEx.True(padded.Pixels.Span.Slice(3 * 7, 7).SequenceEqual(
            new byte[] { 9, 11, 12, 13, 14, 9, 9 }), "Padded row layout.");
        AssertEx.True(padded.Pixels.Span[^7..].ToArray().All(value => value == 9),
            "Bottom padding row.");

        AssertEx.Throws<ArgumentOutOfRangeException>(() =>
        {
            var invalid = new ImageView(pixels, 4, 3, 8, ImagePixelFormat.Gray8);
            ImageBuffer unexpected = ImageProcessor.Crop(in invalid, 3, 0, 2, 1);
            AssertEx.True(unexpected.Pixels.IsEmpty, "Invalid crop must not succeed.");
        });
    }

    private static void ContainAndLetterbox(TestContext _)
    {
        byte[] pixels = Enumerable.Range(0, 6).Select(value => (byte)(value + 1)).ToArray();
        var source = new ImageView(pixels, 3, 2, 3, ImagePixelFormat.Gray8);
        ImageLetterboxLayout layout = ImageProcessor.GetLetterboxLayout(in source, 6, 6);
        AssertEx.Equal(6, layout.ContentWidth);
        AssertEx.Equal(4, layout.ContentHeight);
        AssertEx.Equal(0, layout.Left);
        AssertEx.Equal(1, layout.Top);
        AssertEx.Equal(2d, layout.Scale);
        AssertEx.Equal(2d, layout.ScaleX);
        AssertEx.Equal(2d, layout.ScaleY);

        byte[] roundedPixels = new byte[2 * 3];
        var roundedSource = new ImageView(roundedPixels, 2, 3, 2, ImagePixelFormat.Gray8);
        ImageLetterboxLayout roundedLayout = ImageProcessor.GetLetterboxLayout(
            in roundedSource, 5, 5);
        AssertEx.Equal(3, roundedLayout.ContentWidth);
        AssertEx.Equal(5, roundedLayout.ContentHeight);
        AssertEx.Equal(1.5d, roundedLayout.ScaleX);
        AssertEx.Equal(5d / 3d, roundedLayout.ScaleY);
        AssertEx.True(roundedLayout.ScaleX != roundedLayout.ScaleY,
            "Rounded dimensions require independent inverse scales.");

        ImageLetterbox letterbox = ImageProcessor.Letterbox(in source, 6, 6, 99,
            mode: ImageResizeMode.Nearest);
        AssertEx.Equal(36, letterbox.Image.Pixels.Length);
        AssertEx.True(letterbox.Image.Pixels.Span[..6].ToArray().All(value => value == 99),
            "Letterbox top padding.");
        AssertEx.True(letterbox.Image.Pixels.Span.Slice(6, 6)
            .SequenceEqual(new byte[] { 1, 1, 2, 2, 3, 3 }), "Letterbox content row.");
        AssertEx.True(letterbox.Image.Pixels.Span[^6..].ToArray().All(value => value == 99),
            "Letterbox bottom padding.");

        ImageBuffer contain = ImageProcessor.ResizeToFit(in source, 2, 2,
            mode: ImageResizeMode.Nearest);
        AssertEx.Equal(2, contain.Width);
        AssertEx.Equal(1, contain.Height);

        byte[] destination = Enumerable.Repeat((byte)0xCC, 8 * 6).ToArray();
        ImageLetterboxLayout callerLayout = ImageProcessor.Letterbox(in source, destination, 8,
            6, 6, 77, mode: ImageResizeMode.Nearest);
        AssertEx.Equal(layout, callerLayout);
        for (int row = 0; row < 5; row++)
            AssertEx.True(destination.AsSpan(row * 8 + 6, 2).ToArray().All(value => value == 77),
                $"Letterbox preserves/fills destination stride tail at row {row}: " +
                $"{destination[row * 8 + 6]}, {destination[row * 8 + 7]}.");
    }

    private static void LetterboxTensorParity(TestContext _)
    {
        var random = new Random(814);
        var background = new ImageConversionOptions(13, 109, 241);
        foreach (var format in new[] { ImagePixelFormat.Rgb24, ImagePixelFormat.Bgr24,
            ImagePixelFormat.Rgba32, ImagePixelFormat.Bgra32 })
        foreach (var (w, h, tw, th) in new[] { (1, 1, 8, 8), (11, 7, 11, 7), (4, 27, 17, 11),
            (17, 3, 8, 21), (13, 9, 1, 1), (29, 23, 19, 20), (7, 5, 33, 17),
            (35, 17, 64, 64), (63, 61, 32, 29), (2, 3, 1, 17),
            (67, 45, 23, 23), (69, 41, 23, 23), (70, 45, 23, 23), (383, 258, 224, 224) })
        foreach (bool upscale in new[] { true, false })
        {
            int step = format.BytesPerPixel();
            int stride = w * step + 5;
            byte[] pixels = new byte[h * stride - 5];
            random.NextBytes(pixels);
            // Alternate fully opaque rows with rows that must composite before interpolation.
            if (step == 4)
                for (int y = 0; y < h; y += 2)
                for (int x = 0; x < w; x++)
                    pixels[y * stride + x * step + 3] = 255;
            var source = new ImageView(pixels, w, h, stride, format);
            ImageBuffer rgb = ImageConverter.Convert(in source, ImagePixelFormat.Rgb24, background);
            ImageLetterbox box = ImageProcessor.Letterbox(rgb.View, tw, th, 91, upscale);
            var expected = ImageTensorConverter.ToNchw(box.Image.View);
            float[] actual = Enumerable.Repeat(-1f, 3 * tw * th + 2).ToArray();
            var layout = ImageTensorConverter.LetterboxToNchw(in source, actual.AsSpan(1), tw, th,
                91, upscale, background);
            AssertEx.Equal(box.Layout, layout);
            AssertEx.True(actual[0] == -1f && actual[^1] == -1f, "NCHW output guards.");
            AssertEx.True(MemoryMarshal.AsBytes(expected.Values.Span).SequenceEqual(
                MemoryMarshal.AsBytes(actual.AsSpan(1, 3 * tw * th))),
                $"Fused NCHW mismatch for {format} {w}x{h} -> {tw}x{th}, upscale={upscale}.");
        }
    }

    private static void LetterboxTensorGuards(TestContext _)
    {
        byte[] pixels = new byte[16 * 9 * 4];
        float[] output = new float[32 * 32 * 3];
        AssertEx.Throws<ArgumentException>(() => ImageTensorConverter.LetterboxToNchw(
            new ImageView(pixels, 16, 9, 64, ImagePixelFormat.Rgba32), output.AsSpan(1), 32, 32));
        AssertEx.Throws<ArgumentException>(() => ImageTensorConverter.LetterboxToNchw(
            new ImageView(pixels, 16, 9, 64, ImagePixelFormat.Argb32), output, 32, 32));
        AssertEx.Throws<ArgumentException>(() => ImageTensorConverter.LetterboxToNchw(
            new ImageView(MemoryMarshal.AsBytes(output.AsSpan()), 16, 9, 64, ImagePixelFormat.Rgba32),
            output, 32, 32));
        AssertEx.Throws<OperationCanceledException>(() => ImageTensorConverter.LetterboxToNchw(
            new ImageView(pixels, 16, 9, 64, ImagePixelFormat.Rgba32), output, 32, 32,
            cancellationToken: new CancellationToken(true)));
        AssertEx.True(output.All(v => v == 0f), "Rejected calls must not write padding.");
        var source = new ImageView(pixels, 16, 9, 64, ImagePixelFormat.Rgba32);
        ImageTensorConverter.LetterboxToNchw(in source, output, 32, 32);
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10; i++)
            ImageTensorConverter.LetterboxToNchw(in source, output, 32, 32);
        AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - before);
    }

    private static void LetterboxOpaqueAndLateAlpha(TestContext _)
    {
        var random = new Random(4788);
        var background = new ImageConversionOptions(9, 211, 107);
        foreach (var format in new[] { ImagePixelFormat.Rgba32, ImagePixelFormat.Bgra32 })
        foreach (int width in new[] { 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 65, 640 })
        {
            const int height = 3;
            int stride = width * 4 + 3;
            byte[] pixels = new byte[stride * height - 3];
            random.NextBytes(pixels);
            for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                pixels[y * stride + x * 4 + 3] = 255;
            var source = new ImageView(pixels, width, height, stride, format);
            foreach (byte alpha in new byte[] { 255, 128, 0 })
            {
                pixels[^1] = alpha;
                var rgb = ImageConverter.Convert(in source, ImagePixelFormat.Rgb24, background);
                var expected = ImageTensorConverter.ToNchw(rgb.View);
                float[] result = new float[width * height * 3 + 2];
                result.AsSpan().Fill(-1f);
                ImageTensorConverter.LetterboxToNchw(in source, result.AsSpan(1), width, height,
                    background: background);
                AssertEx.True(result[0] == -1f && result[^1] == -1f &&
                    result.AsSpan(1, expected.Values.Length).SequenceEqual(expected.Values.Span),
                    $"Same-size {format} width={width}, final alpha={alpha}.");
            }
        }
    }

    private static void LetterboxPlanarBoundaries(TestContext _)
    {
        var random = new Random(8831);
        var background = new ImageConversionOptions(61, 53, 3);
        foreach (var format in new[] { ImagePixelFormat.Rgba32, ImagePixelFormat.Bgra32 })
        foreach (int target in new[] { 15, 16, 17, 19, 23, 24, 31, 32, 33, 65 })
        foreach (int width in new[] { 15, 16, target - 1, target, target + 1, 2 * target - 1,
            2 * target, 2 * target + 1, 3 * target, 4 * target - 1, 4 * target, 4 * target + 1 })
        {
            int height = width / 2 + 1;
            int stride = width * 4 + 7;
            byte[] pixels = new byte[stride * height - 7];
            random.NextBytes(pixels);
            for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
                pixels[y * stride + x * 4 + 3] = 255;
            var source = new ImageView(pixels, width, height, stride, format);
            float[] result = new float[3 * target * target + 2];
            foreach (byte alpha in new byte[] { 255, 91 })
            {
                pixels[(height / 2) * stride + (width / 2) * 4 + 3] = alpha;
                var rgb = ImageConverter.Convert(in source, ImagePixelFormat.Rgb24, background);
                var box = ImageProcessor.Letterbox(rgb.View, target, target, 87);
                var expected = ImageTensorConverter.ToNchw(box.Image.View);
                result.AsSpan().Fill(-1f);
                var layout = ImageTensorConverter.LetterboxToNchw(in source, result.AsSpan(1),
                    target, target, 87, background: background);
                AssertEx.Equal(box.Layout, layout);
                AssertEx.True(result[0] == -1f && result[^1] == -1f &&
                    result.AsSpan(1, expected.Values.Length).SequenceEqual(expected.Values.Span),
                    $"Planar {format} width={width}, target={target}, alpha={alpha}.");
            }
        }
    }

    private static void IntegerRatios(TestContext _)
    {
        var random = new Random(5003);
        var background = new ImageConversionOptions(201, 107, 33);
        foreach (var format in new[] { ImagePixelFormat.Rgb24, ImagePixelFormat.Bgr24,
            ImagePixelFormat.Rgba32, ImagePixelFormat.Bgra32 })
        foreach (int width in new[] { 7, 8, 9, 15, 16, 23, 32, 37 })
        foreach (int factor in new[] { 2, 3, 4, 5, 6 })
        {
            const int height = 9;
            int step = format.BytesPerPixel();
            int stride = width * factor * step + 5;
            var pixels = new byte[stride * height * factor - 5];
            random.NextBytes(pixels);
            var source = new ImageView(pixels, width * factor, height * factor, stride, format);
            if (step == 4)
            {
                for (int y = 0; y < source.Height; y++)
                for (int x = 0; x < source.Width; x++)
                    pixels[y * stride + 4 * x + 3] = 255;
            }

            foreach (bool transparency in new[] { false, true })
            {
                if (step == 4 && transparency)
                {
                    int offset = (source.Height - 1 - (factor - 1) / 2) * stride;
                    pixels[offset + (source.Width - 1 - (factor - 1) / 2) * 4 + 3] = 65;
                }
                var rgb = ImageConverter.Convert(in source, ImagePixelFormat.Rgb24, background);
                var normal = ImageProcessor.Letterbox(rgb.View, width, height + 4, 101);
                var expected = ImageTensorConverter.ToNchw(normal.Image.View);
                float[] actual = new float[expected.Values.Length + 2];
                actual.AsSpan().Fill(-1);
                ImageTensorConverter.LetterboxToNchw(in source, actual.AsSpan(1), width,
                    height + 4, 101, background: background);
                AssertEx.True(actual[0] == -1 && actual[^1] == -1 &&
                    actual.AsSpan(1, expected.Values.Length).SequenceEqual(expected.Values.Span),
                    $"Integer ratio {factor}, width {width}, format {format}, transparent {transparency}.");
                if (step == 3)
                    break;
            }
        }
    }

    private static void RgbTensorBoundaries(TestContext _)
    {
        var random = new Random(2111);
        foreach (var format in new[] { ImagePixelFormat.Rgb24, ImagePixelFormat.Bgr24 })
        foreach (int width in new[] { 1, 7, 8, 15, 16, 17, 23, 31, 32, 33, 47, 48, 639, 640 })
        foreach (bool normalize in new[] { false, true })
        {
            const int height = 3;
            const float scale = 1f / 255f;
            int stride = width * 3 + 5;
            int plane = width * height;
            byte[] pixels = new byte[stride * height - 5];
            random.NextBytes(pixels);
            var source = new ImageView(pixels, width, height, stride, format);
            float[] output = new float[plane * 3 + 2];
            output.AsSpan().Fill(-100f);
            float[] mean = normalize ? [0.1f, 0.33f, 0.77f] : [];
            float[] deviation = normalize ? [0.15f, 0.3f, 0.91f] : [];
            ImageTensorConverter.ToNchw(in source, output.AsSpan(1), mean, deviation, scale);
            AssertEx.True(output[0] == -100f && output[^1] == -100f, "NCHW guard pixels.");
            for (int y = 0; y < height; y++)
            for (int x = 0; x < width; x++)
            for (int c = 0; c < 3; c++)
            {
                int offset = format == ImagePixelFormat.Rgb24 ? c : 2 - c;
                float expected = pixels[y * stride + 3 * x + offset] * scale;
                if (normalize)
                    expected = (expected - mean[c]) / deviation[c];
                AssertEx.Equal(expected, output[1 + c * plane + y * width + x]);
            }
        }
    }

    private static void ChwNormalization(TestContext _)
    {
        byte[] bgr = [3, 2, 1, 6, 5, 4];
        var source = new ImageView(bgr, 2, 1, 6, ImagePixelFormat.Bgr24);
        ImageTensorBuffer tensor = ImageTensorConverter.ToChw(in source,
            [0.5f, 0.5f, 0.5f], [0.5f, 0.25f, 0.25f], 1f);
        AssertEx.Equal(3, tensor.Channels);
        AssertEx.Equal(2, tensor.Width);
        AssertEx.Equal(1, tensor.Height);
        AssertEx.Equal(2, tensor.PlaneLength);
        AssertEx.Equal(1, tensor.BatchSize);
        AssertEx.Equal(ImageTensorLayout.Nchw, tensor.Layout);
        AssertClose(tensor.Values.Span, [1, 7, 6, 18, 10, 22], "Normalized BGR to RGB CHW.");

        ImageTensorBuffer interleaved = ImageTensorConverter.ToTensor(in source,
            ImageTensorLayout.Nhwc, [0.5f, 0.5f, 0.5f], [0.5f, 0.25f, 0.25f], 1f);
        AssertEx.Equal(ImageTensorLayout.Nhwc, interleaved.Layout);
        AssertClose(interleaved.Values.Span, [1, 6, 10, 7, 18, 22],
            "Normalized BGR to RGB NHWC.");

        float[] destination = Enumerable.Repeat(float.NaN, tensor.Values.Length).ToArray();
        ImageTensorConverter.ToChw(in source, destination);
        AssertClose(destination, [1f / 255f, 4f / 255f, 2f / 255f, 5f / 255f,
            3f / 255f, 6f / 255f], "Default byte scaling.");
    }

    private static void ChwFormatsAndGuards(TestContext _)
    {
        byte[] gray = [7, 8];
        AssertTensor(gray, ImagePixelFormat.Gray8, [7, 8]);
        AssertTensor([1, 2, 3], ImagePixelFormat.Rgb24, [1, 2, 3]);
        AssertTensor([3, 2, 1], ImagePixelFormat.Bgr24, [1, 2, 3]);
        AssertTensor([1, 2, 3, 4], ImagePixelFormat.Rgba32, [1, 2, 3, 4]);
        AssertTensor([3, 2, 1, 4], ImagePixelFormat.Bgra32, [1, 2, 3, 4]);
        AssertTensor([4, 1, 2, 3], ImagePixelFormat.Argb32, [1, 2, 3, 4]);
        AssertTensor([4, 3, 2, 1], ImagePixelFormat.Abgr32, [1, 2, 3, 4]);

        AssertEx.Throws<ArgumentException>(() =>
        {
            var invalidSource = new ImageView(new byte[] { 1, 2, 3 }, 1, 1, 3,
                ImagePixelFormat.Rgb24);
            ImageTensorConverter.ToChw(in invalidSource, new float[2]);
        });
        AssertEx.Throws<ArgumentException>(() =>
        {
            byte[] shared = new byte[12];
            var overlapSource = new ImageView(shared, 1, 1, 3, ImagePixelFormat.Rgb24);
            Span<float> overlapDestination = MemoryMarshal.Cast<byte, float>(shared.AsSpan());
            ImageTensorConverter.ToChw(in overlapSource, overlapDestination);
        });
        AssertEx.Throws<ArgumentException>(() =>
        {
            var invalidSource = new ImageView(new byte[] { 1, 2, 3 }, 1, 1, 3,
                ImagePixelFormat.Rgb24);
            ImageTensorConverter.ToChw(in invalidSource, [0], [1, 1, 1]);
        });
        AssertEx.Throws<ArgumentOutOfRangeException>(() =>
        {
            var invalidSource = new ImageView(new byte[] { 1, 2, 3 }, 1, 1, 3,
                ImagePixelFormat.Rgb24);
            ImageTensorConverter.ToChw(in invalidSource, [0, 0, 0], [1, 0, 1]);
        });
        AssertEx.Throws<ArgumentOutOfRangeException>(() =>
        {
            var invalidSource = new ImageView(new byte[] { 1, 2, 3 }, 1, 1, 3,
                ImagePixelFormat.Rgb24);
            ImageTensorConverter.ToChw(in invalidSource, [0, 0, 0], [1, 1, 1], float.NaN);
        });
        AssertEx.Throws<ArgumentOutOfRangeException>(() =>
        {
            var invalidSource = new ImageView(new byte[] { 1, 2, 3 }, 1, 1, 3,
                ImagePixelFormat.Rgb24);
            ImageTensorConverter.ToTensor(in invalidSource, new float[3],
                (ImageTensorLayout)99);
        });
        float[] unchanged = [4, 5, 6];
        AssertEx.Throws<OperationCanceledException>(() =>
        {
            var canceledSource = new ImageView(new byte[] { 1, 2, 3 }, 1, 1, 3,
                ImagePixelFormat.Rgb24);
            ImageTensorConverter.ToChw(in canceledSource, unchanged,
                cancellationToken: new CancellationToken(true));
        });
        AssertEx.True(unchanged.SequenceEqual(new float[] { 4, 5, 6 }),
            "Tensor cancellation writes no values.");
    }

    private static void ChwGrayVectorTail(TestContext _)
    {
        const int width = 257;
        byte[] pixels = Enumerable.Range(0, width).Select(value => (byte)value).ToArray();
        var source = new ImageView(pixels, width, 1, width, ImagePixelFormat.Gray8);
        float[] destination = new float[width];
        ImageTensorConverter.ToChw(in source, destination, [17f], [2f], 1f);
        for (int index = 0; index < width; index++)
            AssertEx.Equal((pixels[index] - 17f) / 2f, destination[index]);

        ImageTensorConverter.ToChw(in source, destination, [17f], [2f], 1f);
        long allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int iteration = 0; iteration < 10; iteration++)
            ImageTensorConverter.ToChw(in source, destination, [17f], [2f], 1f);
        AssertEx.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - allocatedBefore);

        byte[] rgb = Enumerable.Range(0, 17 * 3).Select(value => (byte)value).ToArray();
        var rgbSource = new ImageView(rgb, 17, 1, rgb.Length, ImagePixelFormat.Rgb24);
        float[] rgbDestination = new float[17 * 3];
        ImageTensorConverter.ToChw(in rgbSource, rgbDestination, [1f, 2f, 3f],
            [2f, 3f, 4f], 1f);
        for (int pixel = 0; pixel < 17; pixel++)
        {
            AssertEx.Equal((rgb[pixel * 3] - 1f) / 2f, rgbDestination[pixel]);
            AssertEx.Equal((rgb[pixel * 3 + 1] - 2f) / 3f,
                rgbDestination[17 + pixel]);
            AssertEx.Equal((rgb[pixel * 3 + 2] - 3f) / 4f,
                rgbDestination[34 + pixel]);
        }
    }

    private static void AssertTensor(byte[] pixels, ImagePixelFormat format, int[] expected)
    {
        int width = pixels.Length / format.BytesPerPixel();
        var source = new ImageView(pixels, width, 1, pixels.Length, format);
        ImageTensorBuffer tensor = ImageTensorConverter.ToChw(in source, [], [], 1f);
        AssertEx.Equal(ImageTensorConverter.ChannelCount(format), tensor.Channels);
        for (int index = 0; index < expected.Length; index++)
            AssertEx.Equal((float)expected[index], tensor.Values.Span[index]);
    }

    private static byte[] ResizeScalar(in ImageView source, int width, int height)
    {
        int step = source.BytesPerPixel;
        byte[] output = new byte[width * height * step];
        double xScale = (double)source.Width / width;
        double yScale = (double)source.Height / height;
        for (int y = 0; y < height; y++)
        {
            double sourceY = Math.Clamp((y + 0.5d) * yScale - 0.5d,
                0d, source.Height - 1d);
            int y0 = (int)sourceY;
            int y1 = Math.Min(y0 + 1, source.Height - 1);
            double yWeight = sourceY - y0;
            ReadOnlySpan<byte> top = source.Pixels.Slice(y0 * source.StrideBytes);
            ReadOnlySpan<byte> bottom = source.Pixels.Slice(y1 * source.StrideBytes);
            for (int x = 0; x < width; x++)
            {
                double sourceX = Math.Clamp((x + 0.5d) * xScale - 0.5d,
                    0d, source.Width - 1d);
                int x0 = (int)sourceX;
                int x1 = Math.Min(x0 + 1, source.Width - 1);
                double xWeight = sourceX - x0;
                for (int channel = 0; channel < step; channel++)
                {
                    double topValue = top[x0 * step + channel] +
                        (top[x1 * step + channel] - top[x0 * step + channel]) * xWeight;
                    double bottomValue = bottom[x0 * step + channel] +
                        (bottom[x1 * step + channel] - bottom[x0 * step + channel]) * xWeight;
                    output[(y * width + x) * step + channel] =
                        (byte)Math.Clamp((int)(topValue + (bottomValue - topValue) * yWeight +
                            0.5d), 0, 255);
                }
            }
        }
        return output;
    }

    private static int FirstDifference(ReadOnlySpan<byte> first, ReadOnlySpan<byte> second)
    {
        for (int index = 0; index < first.Length; index++)
            if (first[index] != second[index])
                return index;
        return -1;
    }

    private static void AssertClose(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected,
        string message)
    {
        AssertEx.Equal(expected.Length, actual.Length);
        for (int index = 0; index < expected.Length; index++)
            AssertEx.True(MathF.Abs(actual[index] - expected[index]) < 1e-6f,
                $"{message}: index {index}, expected {expected[index]}, actual {actual[index]}.");
    }
}
