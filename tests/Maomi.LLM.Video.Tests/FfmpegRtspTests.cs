using System.Security.Cryptography;
using Maomi.LLM.Image;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class FfmpegRtspTests
{
    private static void Check(bool condition, string message) =>
        FfmpegFixtureManifestTests.Check(condition, message);

    internal static async Task RunAsync(
        FfmpegFixtureSet fixtures,
        string modelDirectory,
        CancellationToken cancellationToken)
    {
        FfmpegFixtureManifest manifest = fixtures.Manifests.Single(item =>
            item.Name == "h264-rtsp-60");
        FfmpegRtspFixture fixture = FfmpegRtspFixture.Load(manifest);
        await using ScriptedRtspServer server = ScriptedRtspServer.Start(fixture);
        await using FfmpegVideoSource source = await FfmpegVideoSource.ConnectRtspAsync(
            server.Uri,
            new FfmpegRtspOptions
            {
                Decoder = FfmpegFileDecodeTests.ToOptions(manifest.Options) with
                {
                    OpenTimeout = TimeSpan.FromSeconds(5),
                    ReadTimeout = TimeSpan.FromSeconds(5),
                },
                InitialReconnectDelay = TimeSpan.Zero,
                MaximumReconnectDelay = TimeSpan.Zero,
                MaximumReconnectAttempts = 2,
                ApplyJitter = false,
            },
            cancellationToken);
        CheckSourceInfo(source.Info, manifest);

        using YoloModel model = YoloRuntime.Load(modelDirectory);
        using YoloSession detection = model.CreateSession();
        int frames = 0;
        int reconnecting = 0;
        int reconnected = 0;
        bool connected = false;
        while (frames < fixture.FrameCount)
        {
            YoloVideoReadResult result = await source.ReadAsync(cancellationToken);
            switch (result.Kind)
            {
                case YoloVideoReadKind.Connected:
                    Check(result.Frame is null && result.Transition is
                        {
                            ConnectionEpoch: 0,
                            Attempt: 0,
                            Reason: YoloVideoReconnectReason.None,
                            RetryDelay.Ticks: 0,
                        }, "RTSP first transition is Connected(0,0).");
                    connected = true;
                    break;

                case YoloVideoReadKind.Reconnecting:
                    Check(result.Frame is null && result.Transition is
                        {
                            ConnectionEpoch: 0,
                            Attempt: 1,
                            Reason: YoloVideoReconnectReason.EndOfStream,
                            RetryDelay.Ticks: 0,
                        }, "RTSP disconnect publishes Reconnecting on the old epoch.");
                    reconnecting++;
                    break;

                case YoloVideoReadKind.Reconnected:
                    Check(result.Frame is null && result.Transition is
                        {
                            ConnectionEpoch: 1,
                            Attempt: 1,
                            Reason: YoloVideoReconnectReason.None,
                            RetryDelay.Ticks: 0,
                        }, "RTSP recovery publishes Reconnected before a new frame.");
                    reconnected++;
                    break;

                case YoloVideoReadKind.Frame:
                    Check(result.Frame is not null && result.Transition is null,
                        "RTSP frame result shape.");
                    using (YoloVideoFrame frame = result.Frame!)
                    {
                        VerifyFrame(frame, fixture, frames);
                        YoloBox[] boxes = Detect(detection, frame);
                        FfmpegFileDecodeTests.CheckBoxes(
                            boxes,
                            manifest.Frames[frames].Boxes,
                            manifest.Name + " frame " + frames);
                    }
                    frames++;
                    break;

                default:
                    throw new InvalidOperationException(
                        "RTSP source ended before the frozen frame set completed.");
            }
        }

        FfmpegFixtureManifestTests.Check(connected && reconnecting == 1 && reconnected == 1,
            "RTSP emits one connected and one recovery transition sequence.");
        FfmpegFixtureManifestTests.Check(server.AcceptedConnections == 2,
            "Scripted RTSP server observes the initial and recovered TCP sessions.");
        Console.WriteLine("PASS FFmpeg RTSP 60-frame reconnect, RGB, and box parity.");
    }

    internal static FfmpegRtspFixture LoadFixture(FfmpegFixtureSet fixtures) =>
        FfmpegRtspFixture.Load(fixtures.Manifests.Single(item =>
            item.Name == "h264-rtsp-60"));

    private static void CheckSourceInfo(
        YoloVideoSourceInfo actual,
        FfmpegFixtureManifest manifest)
    {
        FfmpegExpectedGeometry expected = manifest.Geometry;
        YoloVideoGeometry geometry = actual.Geometry;
        FfmpegFixtureManifestTests.Check(
            geometry.EncodedWidth == expected.EncodedWidth &&
            geometry.EncodedHeight == expected.EncodedHeight &&
            geometry.DisplayWidth == expected.DisplayWidth &&
            geometry.DisplayHeight == expected.DisplayHeight &&
            geometry.DecodedWidth == expected.DecodedWidth &&
            geometry.DecodedHeight == expected.DecodedHeight &&
            geometry.StrideBytes == expected.StrideBytes &&
            geometry.RotationDegrees == expected.RotationDegrees &&
            geometry.SampleAspectRatioNumerator == expected.SampleAspectRatioNumerator &&
            geometry.SampleAspectRatioDenominator == expected.SampleAspectRatioDenominator,
            "RTSP source geometry matches the frozen H.264 fixture.");
        FfmpegFixtureManifestTests.Check(
            actual.MaximumFrameBytes == manifest.Options.MaximumFrameBytes,
            "RTSP source maximum frame bytes match decoder options.");
    }

    private static void VerifyFrame(
        YoloVideoFrame frame,
        FfmpegRtspFixture fixture,
        int frameNumber)
    {
        FfmpegExpectedFrame expected = fixture.Manifest.Frames[frameNumber];
        long expectedEpoch = frameNumber < fixture.ReconnectStartFrame ? 0 : 1;
        long expectedEpochTimestamp = (frameNumber % fixture.ReconnectStartFrame) *
            fixture.TimestampStep;
        long expectedRaw = expectedEpochTimestamp;
        FfmpegFixtureManifestTests.Check(
            frame.Info.SequenceNumber == frameNumber + 1 &&
            frame.Info.ConnectionEpoch == expectedEpoch &&
            frame.Info.PresentationTimestamp is YoloVideoTimestamp timestamp &&
            timestamp.RawValue == expectedRaw &&
            timestamp.EpochValue == expectedEpochTimestamp &&
            timestamp.TimeBaseNumerator == 1 &&
            timestamp.TimeBaseDenominator == fixture.ClockRate,
            $"RTSP frame {frameNumber} sequence={frame.Info.SequenceNumber}, " +
            $"epoch={frame.Info.ConnectionEpoch}, raw={frame.Info.PresentationTimestamp?.RawValue}, " +
            $"epoch-pts={frame.Info.PresentationTimestamp?.EpochValue}, " +
            $"time-base={frame.Info.PresentationTimestamp?.TimeBaseNumerator}/" +
            $"{frame.Info.PresentationTimestamp?.TimeBaseDenominator}; expected " +
            $"sequence={frameNumber + 1}, epoch={expectedEpoch}, raw={expectedRaw}, " +
            $"epoch-pts={expectedEpochTimestamp}, time-base=1/{fixture.ClockRate}.");
        FfmpegFixtureManifestTests.Check(
            frame.Info.Geometry.PixelExtentBytes == frame.Length &&
            frame.Length == expected.RgbLength &&
            frame.Pixels.Length == expected.RgbLength &&
            Convert.ToHexStringLower(SHA256.HashData(frame.Pixels.Span)) == expected.RgbSha256,
            "RTSP decoded RGB24 hash at frame " + frameNumber + ".");
    }

    private static YoloBox[] Detect(YoloSession session, YoloVideoFrame frame)
    {
        ImageView imageView = frame.GetImageView();
        var image = new YoloImage(
            imageView.Pixels, imageView.Width, imageView.Height, imageView.StrideBytes);
        YoloBox[] boxes = session.Detect(in image);
        for (int index = 0; index < boxes.Length; index++)
            boxes[index] = VideoCoordinateMapper.ToDisplay(boxes[index], frame.Info.Geometry);
        return boxes;
    }
}
