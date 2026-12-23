using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static class FfmpegYuv420SamplerTests
{
    internal static void Run()
    {
        Verify(AvPixelFormat.Yuv420P);
        Verify(AvPixelFormat.YuvJ420P);
    }

    private static unsafe void Verify(AvPixelFormat format)
    {
        const int width = 1920;
        const int height = 1080;
        const int yStride = width + 32;
        const int uStride = width / 2 + 16;
        const int vStride = width / 2 + 48;
        var plan = FfmpegGeometry.Create(new(width, height, 1, 1), new FfmpegVideoOptions());
        var requested = plan.Geometry with { DecodedWidth = 640, DecodedHeight = 360, StrideBytes = 1920 };
        using var converter = new FfmpegFrameConverter(plan, 16 << 20);
        using var handle = AvFrameHandle.Allocate();
        var frame = (AvFrame*)handle.DangerousGetHandle();
        frame->Width = width;
        frame->Height = height;
        frame->Format = (int)format;
        var data = (byte**)frame;
        var stride = (int*)frame->LineSize;
        stride[0] = yStride;
        stride[1] = uStride;
        stride[2] = vStride;
        byte[] planes = new byte[yStride * height + (uStride + vStride) * (height / 2) + 64];
        new Random(28851).NextBytes(planes);
        fixed (byte* start = planes)
        {
            try
            {
                data[0] = start;
                data[1] = start + yStride * height;
                data[2] = data[1] + uStride * (height / 2);
                converter.ValidateFrame(frame);
                var selected = converter.SelectGeometry(handle, requested);
                FfmpegFixtureManifestTests.Check(selected == (Avx2.IsSupported ? requested : plan.Geometry),
                    "Only the exact 3:1 AVX2 reduction may select compact RGB.");
                stride[2] = width / 2 - 1;
                FfmpegFixtureManifestTests.Check(converter.SelectGeometry(handle, requested) == plan.Geometry,
                    "A short chroma stride cannot enter the sampling kernel.");
                stride[2] = vStride;
                if (!Avx2.IsSupported)
                    return;

                var info = new YoloVideoFrameInfo(1, 0, null, 0, plan.Geometry);
                using var original = converter.Convert(handle, info);
                using var sampled = converter.Convert(handle, info with { Geometry = selected });
                FfmpegFixtureManifestTests.Check(original.Length == width * height * 3 &&
                    sampled.Length == 640 * 360 * 3, "Each RGB owner exposes its exact valid extent.");
                var full = original.Pixels.Span;
                var reduced = sampled.Pixels.Span;
                for (int row = 0; row < 360; row++)
                {
                    for (int x = 0; x < 640; x++)
                    {
                        int offset = ((row * 3 + 1) * width + x * 3 + 1) * 3;
                        if (!full.Slice(offset, 3).SequenceEqual(reduced.Slice((row * 640 + x) * 3, 3)))
                            throw new InvalidOperationException($"RGB mismatch for {format} at ({x}, {row}).");
                    }
                }

                var reference = Prepare(original);
                var actual = Prepare(sampled);
                FfmpegFixtureManifestTests.Check(reference.AsSpan().SequenceEqual(actual),
                    "Centre sampling preserves every normalized value, including letterbox padding.");
            }
            finally
            {
                // The planes belong to the pinned buffer, never to libavutil.
                data[0] = data[1] = data[2] = null;
            }
        }
    }

    private static float[] Prepare(YoloVideoFrame frame)
    {
        var view = frame.GetImageView();
        var image = new YoloImage(view.Pixels, view.Width, view.Height, view.StrideBytes);
        var tensor = new float[3 * 640 * 640];
        new YoloPreprocessor().Prepare(image, 640, tensor, CancellationToken.None);
        return tensor;
    }
}
