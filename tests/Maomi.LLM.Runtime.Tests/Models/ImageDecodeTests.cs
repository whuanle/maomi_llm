using Maomi.LLM.Image;
using SkiaSharp;
using ImageDecoder = Maomi.LLM.Image.SkiaImageDecoder;

namespace Maomi.LLM.Runtime.Tests.Models;

internal static class ImageDecodeTests
{
    internal static IReadOnlyList<TestCase> All { get; } =
    [
        new("image-decode-formats", Formats),
        new("image-decode-streams-and-limits", StreamsAndLimits),
        new("image-decode-orientation-corruption-alpha", OrientationCorruptionAndAlpha),
        new("image-decode-oriented-native-layouts", OrientedNativeLayouts),
        new("image-decode-animation-and-oriented-limits", AnimationAndOrientedLimits),
        new("image-decode-into-borrowed-pixels", DecodeIntoPixels),
        new("image-decode-into-guards", DecodeIntoGuards),
        new("image-decode-to-nchw", DecodeTensor),
        new("image-decode-turbo-parity", TurboParity),
        new("image-decode-turbo-guards", TurboGuards),
        new("image-decode-native-scaling", NativeScaling),
        new("image-decode-native-scaling-limits", NativeScalingLimits),
        new("image-decode-resize-rgb", DecodeForResize),
    ];

    private const string PngBase64 =
        "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAIAAAD91JpzAAAAFklEQVR4nGP4z8DA8J+BkYHh////DAAe9gT9Ce00PgAAAABJRU5ErkJggg==";
    private const string WebPBase64 =
        "UklGRhwAAABXRUJQVlA4TA8AAAAvAUAAAAcQ9Y/+ByKi/wEA";

    private static void Formats(TestContext _)
    {
        byte[] png = Convert.FromBase64String(PngBase64);
        byte[] rgb = [255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255];
        AssertDecode(png, ImagePixelFormat.Rgb24, rgb);
        AssertDecode(png, ImagePixelFormat.Bgr24,
            [0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255]);
        AssertDecode(png, ImagePixelFormat.Gray8, [77, 149, 29, 255]);
        AssertDecode(png, ImagePixelFormat.Rgba32,
            [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);
        AssertDecode(png, ImagePixelFormat.Bgra32,
            [0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 255, 255, 255, 255]);
        AssertDecode(png, ImagePixelFormat.Argb32,
            [255, 255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255]);
        AssertDecode(png, ImagePixelFormat.Abgr32,
            [255, 0, 0, 255, 255, 0, 255, 0, 255, 255, 0, 0, 255, 255, 255, 255]);

        byte[] bmp = CreateOnePixelBmp(12, 34, 56);
        ImageBuffer decodedBmp = ImageDecoder.Decode(bmp);
        AssertEx.True(decodedBmp.Pixels.Span.SequenceEqual(new byte[] { 12, 34, 56 }),
            "BMP RGB24 decode.");
        ImageBuffer decodedWebP = ImageDecoder.Decode(Convert.FromBase64String(WebPBase64));
        AssertEx.Equal(2, decodedWebP.Width);
        AssertEx.Equal(2, decodedWebP.Height);
        for (int offset = 0; offset < decodedWebP.Pixels.Length; offset += 3)
        {
            AssertEx.True(decodedWebP.Pixels.Span[offset] >= 250, "WebP red channel.");
            AssertEx.True(decodedWebP.Pixels.Span[offset + 1] <= 5, "WebP green channel.");
            AssertEx.True(decodedWebP.Pixels.Span[offset + 2] <= 5, "WebP blue channel.");
        }
        AssertEx.Equal("SkiaSharp", ImageDecoder.BackendName);
    }

    private static void StreamsAndLimits(TestContext _)
    {
        byte[] png = Convert.FromBase64String(PngBase64);
        byte[] prefixed = new byte[png.Length + 3];
        png.CopyTo(prefixed, 3);
        using var stream = new MemoryStream(prefixed, writable: false);
        stream.Position = 3;
        AssertEx.True(ImageDecoder.Decode(stream).Pixels.Span.SequenceEqual(
            ImageDecoder.Decode(png).Pixels.Span), "Seekable stream current position.");
        AssertEx.True(stream.CanRead, "Seekable stream remains open.");

        using var nonSeekable = new NonSeekableStream(png);
        AssertEx.Equal(2, ImageDecoder.Decode(nonSeekable).Width);
        AssertEx.True(nonSeekable.IsOpen, "Non-seekable stream remains open.");

        AssertEx.Throws<InvalidDataException>(() => ImageDecoder.Decode(new byte[] { 1, 2, 3 }));
        AssertEx.Throws<InvalidDataException>(() => ImageDecoder.Decode(png,
            options: new() { MaximumEncodedBytes = 1 }));
        AssertEx.Throws<InvalidDataException>(() => ImageDecoder.Decode(png,
            options: new() { MaximumWidth = 1 }));
        AssertEx.Throws<InvalidDataException>(() => ImageDecoder.Decode(png,
            options: new() { MaximumDecodedBytes = 11 }));
        AssertEx.Throws<InvalidDataException>(() => ImageDecoder.Decode(png,
            ImagePixelFormat.Rgb24, new()
            {
                MaximumDecodedBytes = 12,
                MaximumDecodeWorkingBytes = 27,
            }));
        AssertEx.Equal(4, ImageDecoder.Decode(png, ImagePixelFormat.Gray8, new()
        {
            MaximumDecodedBytes = 4,
            MaximumDecodeWorkingBytes = 20,
        }).Pixels.Length);
        AssertEx.Throws<ArgumentOutOfRangeException>(() => ImageDecoder.Decode(png,
            options: new() { MaximumWidth = 0 }));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => ImageDecoder.Decode(png,
            options: new() { MaximumDecodeWorkingBytes = 0 }));
        var cancellation = new CancellationToken(true);
        OperationCanceledException canceled = AssertEx.Throws<OperationCanceledException>(() =>
            ImageDecoder.Decode(png, cancellationToken: cancellation));
        AssertEx.Equal(cancellation, canceled.CancellationToken);
    }

    private static void OrientationCorruptionAndAlpha(TestContext _)
    {
        byte[] jpeg = CreateJpeg();
        byte[] orientedJpeg = AddExifOrientation(jpeg, 6);
        ImageBuffer raw = ImageDecoder.Decode(orientedJpeg, options: new()
        {
            ApplyOrientation = false,
        });
        AssertEx.Equal(20, raw.Width);
        AssertEx.Equal(30, raw.Height);

        ImageBuffer oriented = ImageDecoder.Decode(orientedJpeg);
        AssertEx.Equal(30, oriented.Width);
        AssertEx.Equal(20, oriented.Height);
        AssertDominant(oriented.Pixels.Span, (5 * 30 + 5) * 3, 255, 0, 255,
            "Exif 6 top-left.");
        AssertDominant(oriented.Pixels.Span, (5 * 30 + 15) * 3, 0, 0, 255,
            "Exif 6 top-center.");
        AssertDominant(oriented.Pixels.Span, (15 * 30 + 15) * 3, 255, 255, 0,
            "Exif 6 bottom-center.");

        AssertEx.Throws<InvalidDataException>(() =>
            ImageDecoder.Decode(jpeg.AsSpan(..20)));

        byte[] png = CreateRgbaPng();
        ImageBuffer rgba = ImageDecoder.Decode(png, ImagePixelFormat.Rgba32);
        AssertEx.True(rgba.Pixels.Span[3] is >= 120 and <= 136, "PNG alpha retained.");
        ImageBuffer rgb = ImageDecoder.Decode(png, ImagePixelFormat.Rgb24,
            options: new() { ConversionOptions = new(0, 0, 255) });
        AssertEx.True(rgb.Pixels.Span[0] >= 120, "PNG red composited.");
        AssertEx.True(rgb.Pixels.Span[2] >= 120, "PNG alpha composited onto blue background.");
    }

    private static void OrientedNativeLayouts(TestContext _)
    {
        byte[] jpeg = CreateJpeg();
        const int bytes = 20 * 30 * 4;
        var options = new ImageDecodeOptions { MaximumDecodeWorkingBytes = 2 * bytes };
        foreach (byte orientation in new byte[] { 2, 3, 4, 5, 6, 7, 8 })
        {
            byte[] encoded = AddExifOrientation(jpeg, orientation);
            var rgb = ImageDecoder.Decode(encoded, ImagePixelFormat.Rgb24);
            foreach (var format in new[] { ImagePixelFormat.Rgba32, ImagePixelFormat.Bgra32 })
            {
                var expected = ImageConverter.Convert(rgb.View, format);
                var result = new byte[bytes + 2];
                var decoded = ImageDecoder.DecodeInto(encoded, result.AsSpan(1), format, options);
                AssertEx.True(result[0] == 0 && result[^1] == 0 && decoded.Width == expected.Width &&
                    decoded.Height == expected.Height && decoded.Pixels.SequenceEqual(expected.Pixels.Span),
                    $"Native orientation {orientation} to {format}.");
                AssertEx.Throws<InvalidDataException>(() => ImageDecoder.Decode(encoded, format,
                    options with { MaximumDecodeWorkingBytes = 2 * bytes - 1 }));
            }
        }
    }

    private static void AnimationAndOrientedLimits(TestContext _)
    {
        byte[] gif = CreateTwoFrameGif();
        ImageBuffer first = ImageDecoder.Decode(gif, ImagePixelFormat.Rgb24);
        AssertEx.True(first.Pixels.Span.SequenceEqual(new byte[]
            { 255, 0, 0, 0, 0, 255 }), "GIF defaults to frame zero.");

        ImageBuffer second = ImageDecoder.Decode(gif, ImagePixelFormat.Rgb24,
            new() { FrameIndex = 1 });
        AssertEx.True(second.Pixels.Span.SequenceEqual(new byte[]
            { 0, 0, 255, 0, 0, 255 }), "GIF frame one composites over its required frame.");
        AssertEx.Throws<InvalidDataException>(() => ImageDecoder.Decode(gif,
            options: new() { FrameIndex = 2 }));
        AssertEx.Throws<ArgumentOutOfRangeException>(() => ImageDecoder.Decode(gif,
            options: new() { FrameIndex = -1 }));

        byte[] orientedJpeg = AddExifOrientation(CreateJpeg(), 6);
        ImageBuffer raw = ImageDecoder.Decode(orientedJpeg, options: new()
        {
            ApplyOrientation = false,
            MaximumWidth = 25,
            MaximumHeight = 30,
        });
        AssertEx.Equal(20, raw.Width);
        AssertEx.Throws<InvalidDataException>(() => ImageDecoder.Decode(orientedJpeg,
            options: new() { MaximumWidth = 25, MaximumHeight = 30 }));
    }

    private static void DecodeIntoPixels(TestContext _)
    {
        byte[] storage = new byte[20 * 30 * 4 + 2];
        foreach ((byte[] encoded, ImageDecodeOptions options) in new (byte[], ImageDecodeOptions)[]
        {
            (Convert.FromBase64String(PngBase64), new()),
            (CreateRgbaPng(), new() { ConversionOptions = new(3, 7, 201) }),
            (AddExifOrientation(CreateJpeg(), 6), new()),
            (CreateTwoFrameGif(), new() { FrameIndex = 1 }),
        })
        foreach (var format in Enum.GetValues<ImagePixelFormat>())
        {
            ImageBuffer expected = ImageDecoder.Decode(encoded, format, options);
            storage.AsSpan().Fill(0xAC);
            ImageView view = ImageDecoder.DecodeInto(encoded, storage.AsSpan(1), format, options);
            AssertEx.Equal(expected.Width, view.Width);
            AssertEx.Equal(expected.Height, view.Height);
            AssertEx.Equal(expected.StrideBytes, view.StrideBytes);
            AssertEx.Equal(format, view.Format);
            AssertEx.True(view.Pixels.SequenceEqual(expected.Pixels.Span), $"DecodeInto {format}.");
            AssertEx.True(storage[0] == 0xAC && storage[1 + view.Pixels.Length] == 0xAC,
                "DecodeInto preserves guard bytes.");
            storage[1] ^= 0xff;
            AssertEx.Equal(storage[1], view.Pixels[0]);

            using var stream = new NonSeekableStream(encoded);
            ImageView streamed = ImageDecoder.DecodeInto(stream,
                storage.AsSpan(0, expected.Pixels.Length), format, options);
            AssertEx.True(stream.IsOpen && streamed.Pixels.SequenceEqual(expected.Pixels.Span),
                "Stream decode uses the exact destination and leaves the stream open.");
        }
    }

    private static void DecodeTensor(TestContext _)
    {
        const int width = 29, height = 21;
        byte[] scratch = new byte[30 * 20 * 4];
        float[] actual = new float[width * height * 3];
        foreach ((byte[] encoded, ImageDecodeOptions options) in new (byte[], ImageDecodeOptions)[]
        {
            (Convert.FromBase64String(PngBase64), new()),
            (CreateRgbaPng(), new() { ConversionOptions = new(17, 99, 255) }),
            (AddExifOrientation(CreateJpeg(), 6), new()),
            (CreateTwoFrameGif(), new() { FrameIndex = 1 }),
        })
        {
            var rgb = ImageDecoder.Decode(encoded, options: options);
            var box = ImageProcessor.Letterbox(rgb.View, width, height, 121);
            var expected = ImageTensorConverter.ToNchw(box.Image.View);
            using var stream = new NonSeekableStream(encoded);
            var layout = ImageDecoder.DecodeToNchw(stream, scratch, actual, width, height, 121,
                options: options);
            AssertEx.Equal(box.Layout, layout);
            AssertEx.True(stream.IsOpen && expected.Values.Span.SequenceEqual(actual),
                "Fused decode preserves rotation, frame, background, padding and stream ownership.");
        }
        byte[] png = Convert.FromBase64String(PngBase64);
        AssertEx.Throws<ArgumentException>(() => ImageDecoder.DecodeToNchw(png, new byte[15],
            actual, width, height));
        AssertEx.Throws<ArgumentException>(() => ImageDecoder.DecodeToNchw(png, scratch,
            actual.AsSpan(1), width, height));
        AssertEx.Throws<ArgumentException>(() => ImageDecoder.DecodeToNchw(png,
            System.Runtime.InteropServices.MemoryMarshal.AsBytes(actual.AsSpan()), actual, width, height));
        AssertEx.Throws<InvalidDataException>(() => ImageDecoder.DecodeToNchw(png, scratch,
            actual, width, height, options: new() { MaximumDecodedBytes = 15 }));
        AssertEx.Throws<OperationCanceledException>(() => ImageDecoder.DecodeToNchw(png, scratch,
            actual, width, height, cancellationToken: new CancellationToken(true)));
    }

    private static void DecodeIntoGuards(TestContext _)
    {
        byte[] png = Convert.FromBase64String(PngBase64);
        byte[] storage = new byte[16];
        AssertEx.Throws<ArgumentException>(() => ImageDecoder.DecodeInto(png, Array.Empty<byte>()));
        AssertEx.Throws<ArgumentException>(() => ImageDecoder.DecodeInto(png, png.AsSpan(1)));
        AssertEx.Throws<ArgumentException>(() => ImageDecoder.DecodeInto(png, storage.AsSpan(0, 11)));
        AssertEx.Throws<ArgumentException>(() => ImageDecoder.DecodeInto(png, storage.AsSpan(0, 15),
            ImagePixelFormat.Rgba32));
        AssertEx.Throws<InvalidDataException>(() => ImageDecoder.DecodeInto(png, storage,
            options: new() { MaximumDecodedBytes = 11 }));
        AssertEx.Throws<InvalidDataException>(() => ImageDecoder.DecodeInto(png, storage,
            options: new() { MaximumDecodeWorkingBytes = 27 }));
        using var stream = new MemoryStream(png);
        AssertEx.Throws<InvalidDataException>(() => ImageDecoder.DecodeInto(stream, storage,
            options: new() { MaximumEncodedBytes = 1 }));
        AssertEx.Throws<OperationCanceledException>(() => ImageDecoder.DecodeInto(png, storage,
            cancellationToken: new CancellationToken(true)));
        AssertEx.True(storage.All(v => v == 0), "Rejected decodes leave destination intact.");
    }

    private static void AssertDecode(byte[] encoded, ImagePixelFormat format, byte[] expected)
    {
        ImageBuffer decoded;
        try
        {
            decoded = ImageDecoder.Decode(encoded, format);
        }
        catch (Exception error)
        {
            throw new InvalidOperationException($"Could not decode as {format}.", error);
        }
        AssertEx.Equal(2, decoded.Width);
        AssertEx.Equal(2, decoded.Height);
        AssertEx.Equal(format, decoded.Format);
        AssertEx.True(decoded.Pixels.Span.SequenceEqual(expected), $"Decode as {format}.");
    }

    private static byte[] CreateOnePixelBmp(byte red, byte green, byte blue)
    {
        byte[] bytes = new byte[58];
        bytes[0] = (byte)'B';
        bytes[1] = (byte)'M';
        BitConverter.GetBytes(58).CopyTo(bytes, 2);
        BitConverter.GetBytes(54).CopyTo(bytes, 10);
        BitConverter.GetBytes(40).CopyTo(bytes, 14);
        BitConverter.GetBytes(1).CopyTo(bytes, 18);
        BitConverter.GetBytes(1).CopyTo(bytes, 22);
        BitConverter.GetBytes((short)1).CopyTo(bytes, 26);
        BitConverter.GetBytes((short)24).CopyTo(bytes, 28);
        bytes[54] = blue;
        bytes[55] = green;
        bytes[56] = red;
        return bytes;
    }

    private static void TurboParity(TestContext _)
    {
        byte[] jpeg = CreateJpeg();
        byte[] oriented = AddExifOrientation(jpeg, 6);
        byte[] storage = new byte[20 * 30 * 4 + 2];
        foreach (var (input, options, direct) in new (byte[], ImageDecodeOptions, bool)[]
        {
            (jpeg, new(), true),
            (oriented, new(), false),
            (oriented, new() { ApplyOrientation = false }, true),
            (CreateRgbaPng(), new() { ConversionOptions = new(0, 0, 127) }, false),
            (CreateTwoFrameGif(), new() { FrameIndex = 1 }, false),
        })
        foreach (var format in Enum.GetValues<ImagePixelFormat>())
        {
            var reference = ImageDecoder.Decode(input, format, options);
            var owned = Maomi.LLM.Image.ImageDecoder.Decode(TurboJpegImageDecoder.Instance,
                input, format, options);
            AssertEx.True(owned.Pixels.Span.SequenceEqual(reference.Pixels.Span),
                $"TurboJPEG owned {format}.");
            storage.AsSpan().Fill(0xac);
            using var stream = new NonSeekableStream(input);
            var image = TurboJpegImageDecoder.DecodeInto(stream,
                storage.AsSpan(1, reference.Pixels.Length), out bool native, format, options);
            AssertEx.Equal(direct && format != ImagePixelFormat.Gray8, native);
            AssertEx.Equal(reference.Width, image.Width);
            AssertEx.Equal(reference.Height, image.Height);
            AssertEx.True(image.Pixels.SequenceEqual(reference.Pixels.Span) && stream.IsOpen &&
                storage[0] == 0xac && storage[1 + reference.Pixels.Length] == 0xac,
                $"TurboJPEG borrowed {format} and guards.");
        }
    }

    private static void TurboGuards(TestContext context)
    {
        byte[] input = CreateJpeg();
        byte[] storage = new byte[20 * 30 * 4];
        foreach (var limits in new ImageDecodeOptions[]
        {
            new() { MaximumEncodedBytes = input.Length - 1 },
            new() { MaximumWidth = 19 },
            new() { MaximumHeight = 29 },
            new() { MaximumDecodedBytes = storage.Length - 1 },
            new() { MaximumDecodeWorkingBytes = storage.Length - 1 },
            new() { FrameIndex = 1 },
        })
            AssertEx.Throws<InvalidDataException>(() =>
                TurboJpegImageDecoder.DecodeInto(input, storage, out _, options: limits));
        AssertEx.Throws<ArgumentException>(() =>
            TurboJpegImageDecoder.DecodeInto(input, storage.AsSpan(1), out _));
        AssertEx.Throws<ArgumentException>(() =>
            TurboJpegImageDecoder.DecodeInto(input, input, out _));
        AssertEx.Throws<InvalidDataException>(() =>
            TurboJpegImageDecoder.DecodeInto(input.AsSpan(0, 20), storage, out _));
        AssertEx.Throws<InvalidDataException>(() =>
            TurboJpegImageDecoder.DecodeInto(input.AsSpan(..^10), storage, out _));
        AssertEx.Throws<OperationCanceledException>(() =>
            TurboJpegImageDecoder.DecodeInto(input, storage, out _,
                cancellationToken: new CancellationToken(true)));
    }

    private static void NativeScaling(TestContext context)
    {
        const int size = 32;
        const int length = 3 * size * size;
        byte[] jpeg = CreateJpeg();
        var output = new float[length + 2];
        foreach (var (w, h, dw, dh) in new[] { (101, 55, 38, 21), (55, 101, 21, 38),
            (128, 72, 32, 18), (72, 128, 18, 32), (256, 256, 32, 32), (32, 32, 32, 32),
            (17, 9, 17, 9) })
        {
            byte[] input = SolidJpeg(w, h);
            var original = ImageDecoder.Decode(input, ImagePixelFormat.Rgba32);
            var expected = ImageProcessor.GetLetterboxLayout(original.View, size, size, false);
            output.AsSpan().Fill(-1f);
            using var stream = new NonSeekableStream(input);
            var result = TurboJpegImageDecoder.DecodeToNchw(stream, output.AsSpan(1), size, size,
                useNativeScaling: true, paddingValue: 0, allowUpscaling: false);
            AssertEx.Equal(expected, result.Layout);
            AssertEx.Equal(dw, result.DecodedWidth);
            AssertEx.Equal(dh, result.DecodedHeight);
            AssertEx.Equal(w > size || h > size, result.IsScaled);
            AssertEx.True(result.UsedTurboJpeg && stream.IsOpen && output[0] == -1f &&
                output[^1] == -1f, "Native scaling must respect the stream and tensor bounds.");
            for (int y = 0; y < size; y++)
            for (int x = 0; x < size; x++)
            {
                bool content = x >= expected.Left && x < expected.Left + expected.ContentWidth &&
                    y >= expected.Top && y < expected.Top + expected.ContentHeight;
                AssertEx.Equal(content, output[1 + y * size + x] > 0);
            }
        }

        foreach (byte[] input in new[] { jpeg, AddExifOrientation(jpeg, 6), CreateRgbaPng() })
        {
            var options = new ImageDecodeOptions { ConversionOptions = new(71, 133, 211) };
            var rgba = ImageDecoder.Decode(input, ImagePixelFormat.Rgba32, options);
            float[] baseline = new float[3 * 8 * 8];
            var layout = ImageTensorConverter.LetterboxToNchw(rgba.View, baseline, 8, 8,
                background: options.ConversionOptions);
            var result = TurboJpegImageDecoder.DecodeToNchw(input, output, 8, 8,
                useNativeScaling: input != jpeg, options: options);
            AssertEx.Equal(layout, result.Layout);
            AssertEx.Equal(input == jpeg, result.UsedTurboJpeg);
            AssertEx.True(!result.IsScaled && baseline.AsSpan().SequenceEqual(output.AsSpan(0,
                baseline.Length)), "Default and fallback paths must preserve the original tensor.");
        }
    }

    private static void NativeScalingLimits(TestContext context)
    {
        byte[] input = SolidJpeg(128, 72);
        float[] output = new float[3 * 32 * 32];
        var limits = new ImageDecodeOptions { MaximumDecodeWorkingBytes = 32 * 18 * 4 };
        var scaled = TurboJpegImageDecoder.DecodeToNchw(input, output, 32, 32, true, options: limits);
        AssertEx.True(scaled.IsScaled, "Native scaling fits the smaller working buffer.");
        AssertEx.Throws<InvalidDataException>(() =>
            TurboJpegImageDecoder.DecodeToNchw(input, output, 32, 32, options: limits));
        foreach (var invalid in new[] { limits with { MaximumWidth = 127 },
            limits with { MaximumHeight = 71 }, limits with { MaximumDecodedBytes = 128 * 72 * 4 - 1 },
            limits with { MaximumDecodeWorkingBytes = 32 * 18 * 4 - 1 },
            limits with { MaximumEncodedBytes = input.Length - 1 } })
            AssertEx.Throws<InvalidDataException>(() =>
                TurboJpegImageDecoder.DecodeToNchw(input, output, 32, 32, true, options: invalid));
        AssertEx.Throws<ArgumentException>(() =>
            TurboJpegImageDecoder.DecodeToNchw(input, output.AsSpan(1), 32, 32, true));
        AssertEx.Throws<ArgumentException>(() =>
            TurboJpegImageDecoder.DecodeToNchw(System.Runtime.InteropServices.MemoryMarshal.AsBytes(
                output.AsSpan()), output, 32, 32, true));
        AssertEx.Throws<InvalidDataException>(() =>
            TurboJpegImageDecoder.DecodeToNchw(input.AsSpan(..^10), output, 32, 32, true));
        AssertEx.Throws<OperationCanceledException>(() =>
            TurboJpegImageDecoder.DecodeToNchw(input, output, 32, 32, true,
                cancellationToken: new CancellationToken(true)));
    }

    private static void DecodeForResize(TestContext context)
    {
        byte[] jpeg = SolidJpeg(768, 192);
        var baseline = TurboJpegImageDecoder.DecodeForResize(jpeg, 320, 48, out bool native);
        AssertEx.True(!native && baseline.Width == 768 && baseline.Height == 192 &&
            baseline.Pixels.Span.SequenceEqual(ImageDecoder.Decode(jpeg).Pixels.Span),
            "RGB decode preserves full size by default.");
        var scaled = TurboJpegImageDecoder.DecodeForResize(jpeg, 320, 48, out native, true);
        AssertEx.True(native && scaled.Width == 192 && scaled.Height == 48 &&
            scaled.Format == ImagePixelFormat.Rgb24 && scaled.Pixels.Length == 192 * 48 * 3,
            "Native scaling returns owned RGB24 pixels for OCR.");
        var oriented = TurboJpegImageDecoder.DecodeForResize(AddExifOrientation(jpeg, 6),
            320, 48, out native, true);
        AssertEx.True(!native && oriented.Width == 192 && oriented.Height == 768,
            "Skia fallback preserves orientation.");
        AssertEx.Throws<ArgumentOutOfRangeException>(() =>
            TurboJpegImageDecoder.DecodeForResize(jpeg, 320, 0, out _));
        AssertEx.Throws<InvalidDataException>(() =>
            TurboJpegImageDecoder.DecodeForResize(jpeg, 320, 48, out _, true,
                new() { MaximumWidth = 767 }));
    }

    private static byte[] SolidJpeg(int width, int height)
    {
        using var bitmap = new SKBitmap(width, height, SKColorType.Rgba8888, SKAlphaType.Opaque);
        bitmap.Erase(SKColors.White);
        using var image = SKImage.FromBitmap(bitmap);
        using var data = image.Encode(SKEncodedImageFormat.Jpeg, 90);
        return data.ToArray();
    }

    private static byte[] CreateJpeg()
    {
        const int block = 10;
        using var bitmap = new SKBitmap(block * 2, block * 3, SKColorType.Rgba8888,
            SKAlphaType.Opaque);
        SKColor[] colors = [SKColors.Red, SKColors.Green, SKColors.Blue, SKColors.Yellow,
            SKColors.Magenta, SKColors.Cyan];
        for (int y = 0; y < bitmap.Height; y++)
        for (int x = 0; x < bitmap.Width; x++)
            bitmap.SetPixel(x, y, colors[(y / block) * 2 + x / block]);
        using SKImage image = SKImage.FromBitmap(bitmap);
        using SKData encoded = image.Encode(SKEncodedImageFormat.Jpeg, 100);
        return encoded.ToArray();
    }

    private static byte[] CreateRgbaPng()
    {
        using var bitmap = new SKBitmap(1, 1, SKColorType.Rgba8888, SKAlphaType.Unpremul);
        bitmap.SetPixel(0, 0, new SKColor(255, 0, 0, 128));
        using SKImage image = SKImage.FromBitmap(bitmap);
        using SKData encoded = image.Encode(SKEncodedImageFormat.Png, 100);
        return encoded.ToArray();
    }

    private static byte[] CreateTwoFrameGif()
    {
        byte[] header =
        [
            (byte)'G', (byte)'I', (byte)'F', (byte)'8', (byte)'9', (byte)'a',
            2, 0, 1, 0, 0x80, 0, 0,
            255, 0, 0, 0, 0, 255,
        ];
        byte[] first = [
            0x21, 0xf9, 4, 0, 0, 0, 0, 0,
            0x2c, 0, 0, 0, 0, 2, 0, 1, 0, 0,
            2, 2, 0x44, 0x0a, 0,
        ];
        byte[] second = [
            0x21, 0xf9, 4, 0, 0, 0, 0, 0,
            0x2c, 0, 0, 0, 0, 1, 0, 1, 0, 0,
            2, 2, 0x0c, 0x0a, 0,
        ];
        byte[] result = new byte[header.Length + first.Length + second.Length + 1];
        header.CopyTo(result, 0);
        first.CopyTo(result, header.Length);
        second.CopyTo(result, header.Length + first.Length);
        result[^1] = 0x3b;
        return result;
    }

    private static byte[] AddExifOrientation(byte[] jpeg, byte orientation)
    {
        byte[] segment =
        [
            0xff, 0xe1, 0x00, 0x22,
            0x45, 0x78, 0x69, 0x66, 0x00, 0x00,
            0x49, 0x49, 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00,
            0x01, 0x00,
            0x12, 0x01, 0x03, 0x00, 0x01, 0x00, 0x00, 0x00, orientation, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00,
        ];
        byte[] result = new byte[jpeg.Length + segment.Length];
        jpeg.AsSpan(0, 2).CopyTo(result);
        segment.CopyTo(result, 2);
        jpeg.AsSpan(2).CopyTo(result.AsSpan(2 + segment.Length));
        return result;
    }

    private static void AssertDominant(ReadOnlySpan<byte> pixels, int offset, int red, int green,
        int blue, string message)
    {
        string actual = $"{pixels[offset]},{pixels[offset + 1]},{pixels[offset + 2]}";
        AssertEx.True(Math.Abs(pixels[offset] - red) < 40, $"{message} Actual {actual}.");
        AssertEx.True(Math.Abs(pixels[offset + 1] - green) < 40, $"{message} Actual {actual}.");
        AssertEx.True(Math.Abs(pixels[offset + 2] - blue) < 40, $"{message} Actual {actual}.");
    }

    private sealed class NonSeekableStream(byte[] bytes) : MemoryStream(bytes, writable: false)
    {
        public bool IsOpen { get; private set; } = true;
        public override bool CanSeek => false;
        public override long Length => throw new NotSupportedException();
        public override long Position
        {
            get => throw new NotSupportedException();
            set => throw new NotSupportedException();
        }
        protected override void Dispose(bool disposing)
        {
            IsOpen = false;
            base.Dispose(disposing);
        }
    }
}
