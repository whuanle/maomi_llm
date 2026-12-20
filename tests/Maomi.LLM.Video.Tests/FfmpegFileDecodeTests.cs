using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class FfmpegFileDecodeTests
{
    internal static async Task<IReadOnlyList<FfmpegParityEvidence>> RunAsync(
        FfmpegFixtureSet fixtures,
        string modelDirectory,
        CancellationToken cancellationToken)
    {
        using YoloModel model = YoloRuntime.Load(modelDirectory);
        var evidence = new List<FfmpegParityEvidence>();

        foreach (string name in new[] { "h264-1080p", "h265-1080p" })
        {
            FfmpegFixtureManifest manifest = fixtures.Primary(name);
            await using FfmpegVideoSource source = await FfmpegVideoSource.OpenFileAsync(
                manifest.MediaPath, ToOptions(manifest.Options), cancellationToken);
            CheckGeometry(source.Info.Geometry, manifest.Geometry);
            CheckRateAndDuration(source.Info, manifest.Timing);
            var observer = new ValidatingVideoSource(source, manifest, evidence);
            await using var session = YoloVideoSession.Create(model);
            int connected = 0;
            int frames = 0;
            await foreach (YoloVideoEvent item in session.ProcessAsync(
                observer, new YoloVideoOptions(), cancellationToken))
            {
                if (item.Kind == YoloVideoEventKind.Transition)
                {
                    FfmpegFixtureManifestTests.Check(item.Transition!.Value.Kind ==
                        YoloVideoReadKind.Connected &&
                        item.Transition.Value.ConnectionEpoch == 0 &&
                        item.Transition.Value.Attempt == 0,
                        "File source emits Connected(0,0) once.");
                    connected++;
                    continue;
                }

                FfmpegExpectedFrame expected = manifest.Frames[frames];
                CheckBoxes(item.Frame!.Boxes, expected.Boxes, manifest.Name + " frame " + frames);
                FfmpegParityEvidence? frameEvidence = evidence.SingleOrDefault(item2 =>
                    item2.ManifestName == manifest.Name && item2.FrameNumber == frames);
                if (frameEvidence is not null)
                    frameEvidence.Boxes = item.Frame.Boxes.ToArray();
                frames++;
            }
            FfmpegFixtureManifestTests.Check(connected == 1 && frames == 60,
                "Primary video emits one Connected and exactly 60 frames.");
            FfmpegFixtureManifestTests.Check(observer.EndOfStreamCount == 1,
                "Primary video emits one end-of-stream result.");
        }

        foreach (FfmpegFixtureManifest manifest in fixtures.Manifests.Where(item =>
            item.Failure is null && item.FrameCount < 60))
            await VerifyEdgeAsync(manifest, cancellationToken);

        Console.WriteLine("PASS FFmpeg H.264/H.265 file fixtures.");
        Console.WriteLine("PASS FFmpeg RGB and box parity.");
        return evidence;
    }

    internal static FfmpegVideoOptions ToOptions(FfmpegDecodeOptions options) => new()
    {
        MaximumWidth = options.MaximumWidth,
        MaximumHeight = options.MaximumHeight,
        MaximumFrameBytes = options.MaximumFrameBytes,
        DecoderThreads = options.DecoderThreads,
    };

    private static async Task VerifyEdgeAsync(
        FfmpegFixtureManifest manifest,
        CancellationToken cancellationToken)
    {
        await using FfmpegVideoSource source = await FfmpegVideoSource.OpenFileAsync(
            manifest.MediaPath, ToOptions(manifest.Options), cancellationToken);
        CheckGeometry(source.Info.Geometry, manifest.Geometry);
        YoloVideoReadResult connected = await source.ReadAsync(cancellationToken);
        CheckConnected(connected);
        for (int index = 0; index < manifest.FrameCount; index++)
        {
            YoloVideoReadResult read = await source.ReadAsync(cancellationToken);
            FfmpegFixtureManifestTests.Check(read.Kind == YoloVideoReadKind.Frame &&
                read.Frame is not null && read.Transition is null, "Edge frame result shape.");
            using YoloVideoFrame frame = read.Frame!;
            VerifyFrame(frame, manifest.Frames[index], index, manifest.Geometry);
        }
        FfmpegFixtureManifestTests.Check((await source.ReadAsync(cancellationToken)).Kind ==
            YoloVideoReadKind.EndOfStream, "Edge source reaches EOS.");
    }

    private static void CheckConnected(YoloVideoReadResult result) =>
        FfmpegFixtureManifestTests.Check(result.Kind == YoloVideoReadKind.Connected &&
            result.Frame is null && result.Transition is { ConnectionEpoch: 0, Attempt: 0 },
            "File source first emits Connected(0,0).");

    private static void CheckGeometry(
        YoloVideoGeometry actual,
        FfmpegExpectedGeometry expected)
    {
        FfmpegFixtureManifestTests.Check(
            actual.EncodedWidth == expected.EncodedWidth &&
            actual.EncodedHeight == expected.EncodedHeight &&
            actual.DisplayWidth == expected.DisplayWidth &&
            actual.DisplayHeight == expected.DisplayHeight &&
            actual.DecodedWidth == expected.DecodedWidth &&
            actual.DecodedHeight == expected.DecodedHeight &&
            actual.StrideBytes == expected.StrideBytes &&
            actual.RotationDegrees == expected.RotationDegrees &&
            actual.SampleAspectRatioNumerator == expected.SampleAspectRatioNumerator &&
            actual.SampleAspectRatioDenominator == expected.SampleAspectRatioDenominator,
            "Source geometry matches its frozen manifest.");
    }

    private static void CheckRateAndDuration(
        YoloVideoSourceInfo actual,
        FfmpegExpectedTiming expected)
    {
        FfmpegFixtureManifestTests.Check(actual.NominalFramesPerSecond is double rate
            ? expected.NominalFramesPerSecond is double frozen &&
                Math.Abs(rate - frozen) <= 0.000001
            : expected.NominalFramesPerSecond is null,
            "Source nominal frame rate.");
        FfmpegFixtureManifestTests.Check(actual.Duration?.Ticks == expected.DurationTicks,
            "Source duration.");
    }

    internal static void VerifyFrame(
        YoloVideoFrame frame,
        FfmpegExpectedFrame expected,
        long index,
        FfmpegExpectedGeometry expectedGeometry)
    {
        CheckGeometry(frame.Info.Geometry, expectedGeometry);
        FfmpegFixtureManifestTests.Check(frame.Info.SequenceNumber == index + 1 &&
            frame.Info.ConnectionEpoch == 0 &&
            frame.Info.Geometry.PixelExtentBytes == frame.Length &&
            frame.Length == expected.RgbLength &&
            frame.Pixels.Length == expected.RgbLength,
            "Frame sequence and exact visible ownership.");
        FfmpegFixtureManifestTests.Check(Convert.ToHexStringLower(
            SHA256.HashData(frame.Pixels.Span)) == expected.RgbSha256,
            "Decoded RGB24 hash at frame " + index + ".");
        FfmpegFixtureManifestTests.Check(
            frame.Info.PresentationTimestamp?.RawValue == expected.Pts &&
            frame.Info.PresentationTimestamp?.EpochValue == expected.EpochPts,
            "Decoded PTS at frame " + index + ".");
        FfmpegFixtureManifestTests.Check(frame.Info.MonotonicArrivalTicks > 0,
            "Frame monotonic arrival timestamp.");
    }

    internal static void CheckBoxes(
        IReadOnlyList<YoloBox> actual,
        IReadOnlyList<FfmpegExpectedBox> expected,
        string description)
    {
        FfmpegFixtureManifestTests.Check(actual.Count == expected.Count,
            description + " box count.");
        for (int index = 0; index < expected.Count; index++)
        {
            YoloBox box = actual[index];
            FfmpegExpectedBox frozen = expected[index];
            FfmpegFixtureManifestTests.Check(
                Math.Abs(box.X - frozen.X) <= frozen.XTolerance &&
                Math.Abs(box.Y - frozen.Y) <= frozen.YTolerance &&
                Math.Abs(box.Width - frozen.Width) <= frozen.WidthTolerance &&
                Math.Abs(box.Height - frozen.Height) <= frozen.HeightTolerance &&
                box.ClassId == frozen.ClassId &&
                box.ClassName == frozen.ClassName &&
                Math.Abs(box.Confidence - frozen.Confidence) <=
                    frozen.ConfidenceTolerance,
                description + " ordered box " + index + ".");
        }
    }
}

internal sealed class FfmpegParityEvidence
{
    internal required string ManifestName { get; init; }
    internal required int FrameNumber { get; init; }
    internal required byte[] Pixels { get; init; }
    internal YoloBox[] Boxes { get; set; } = [];
}

internal sealed class ValidatingVideoSource(
    FfmpegVideoSource inner,
    FfmpegFixtureManifest manifest,
    List<FfmpegParityEvidence> evidence) : IYoloVideoSource
{
    internal int EndOfStreamCount { get; private set; }

    public YoloVideoSourceInfo Info => inner.Info;

    public async ValueTask<YoloVideoReadResult> ReadAsync(
        CancellationToken cancellationToken = default)
    {
        YoloVideoReadResult result = await inner.ReadAsync(cancellationToken);
        if (result.Kind == YoloVideoReadKind.Frame)
        {
            int number = checked((int)(result.Frame!.Info.SequenceNumber - 1));
            FfmpegFileDecodeTests.VerifyFrame(
                result.Frame, manifest.Frames[number], number, manifest.Geometry);
            if (manifest.ParityPngs.Any(item => item.FrameNumber == number))
            {
                evidence.Add(new FfmpegParityEvidence
                {
                    ManifestName = manifest.Name,
                    FrameNumber = number,
                    Pixels = result.Frame.Pixels.ToArray(),
                });
            }
        }
        else if (result.Kind == YoloVideoReadKind.EndOfStream)
        {
            EndOfStreamCount++;
        }
        return result;
    }

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}
