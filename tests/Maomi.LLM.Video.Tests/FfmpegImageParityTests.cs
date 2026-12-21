using System.Security.Cryptography;
using Maomi.LLM.Image;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class FfmpegImageParityTests
{
    internal static void Run(
        FfmpegFixtureSet fixtures,
        IReadOnlyList<FfmpegParityEvidence> evidence,
        string modelDirectory)
    {
        using YoloModel model = YoloRuntime.Load(modelDirectory);
        using YoloSession session = model.CreateSession();
        foreach (FfmpegFixtureManifest manifest in fixtures.Manifests.Where(item =>
            item.Container != "rtp-over-tcp" && item.ParityPngs.Count != 0))
        {
            foreach (FfmpegParityPng parity in manifest.ParityPngs)
            {
                byte[] encoded = File.ReadAllBytes(parity.Path);
                FfmpegFixtureManifestTests.Check(encoded.Length >= 8 && encoded.AsSpan(0, 8)
                    .SequenceEqual(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }),
                    "Parity fixture is a PNG encoded image.");
                ImageBuffer decoded = SkiaImageDecoder.Decode(encoded, ImagePixelFormat.Rgb24);
                FfmpegFixtureManifestTests.Check(!string.IsNullOrWhiteSpace(
                    SkiaImageDecoder.BackendName), "Maomi.LLM.Image decoder backend is active.");

                FfmpegParityEvidence video = evidence.Single(item =>
                    item.ManifestName == manifest.Name && item.FrameNumber == parity.FrameNumber);
                FfmpegFixtureManifestTests.Check(decoded.Pixels.Span.SequenceEqual(video.Pixels) &&
                    decoded.Pixels.Length == parity.RgbLength &&
                    Convert.ToHexStringLower(SHA256.HashData(decoded.Pixels.Span)) ==
                        parity.RgbSha256,
                    "PNG and video RGB bytes match exactly.");

                IReadOnlyList<YoloBox> boxes = session.Detect(encoded);
                FfmpegFileDecodeTests.CheckBoxes(
                    boxes, manifest.Frames[parity.FrameNumber].Boxes,
                    "Encoded-image frozen parity " + manifest.Name + " frame " + parity.FrameNumber);
                CheckVideoBoxes(boxes, video.Boxes, manifest.Frames[parity.FrameNumber].Boxes);
            }
        }
        Console.WriteLine("PASS Maomi.LLM.Image/video RGB and box parity.");
    }

    private static void CheckVideoBoxes(
        IReadOnlyList<YoloBox> encoded,
        IReadOnlyList<YoloBox> video,
        IReadOnlyList<FfmpegExpectedBox> expected)
    {
        FfmpegFixtureManifestTests.Check(encoded.Count == video.Count,
            "Encoded-image and video box counts match.");
        for (int index = 0; index < encoded.Count; index++)
        {
            FfmpegExpectedBox tolerance = expected[index];
            YoloBox left = encoded[index];
            YoloBox right = video[index];
            FfmpegFixtureManifestTests.Check(
                Math.Abs(left.X - right.X) <= tolerance.XTolerance &&
                Math.Abs(left.Y - right.Y) <= tolerance.YTolerance &&
                Math.Abs(left.Width - right.Width) <= tolerance.WidthTolerance &&
                Math.Abs(left.Height - right.Height) <= tolerance.HeightTolerance &&
                left.ClassId == right.ClassId && left.ClassName == right.ClassName &&
                Math.Abs(left.Confidence - right.Confidence) <=
                    tolerance.ConfidenceTolerance,
                "Encoded-image and video ordered box " + index + " match.");
        }
    }
}
