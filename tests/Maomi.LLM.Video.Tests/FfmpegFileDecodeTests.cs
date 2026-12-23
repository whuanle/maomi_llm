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
        FfmpegYuv420SamplerTests.Run();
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

        foreach (string name in new[] { "h264-1080p", "h265-1080p", "vfr", "rotation" })
        {
            FfmpegFixtureManifest manifest = fixtures.Manifests.Single(item => item.Name == name);
            await VerifyEarlySamplingAsync(model, manifest, cancellationToken);
        }
        await VerifyBackpressureDisposalAsync(fixtures.Primary("h264-1080p"), model, cancellationToken);
        Console.WriteLine("PASS FFmpeg H.264/H.265 file fixtures.");
        Console.WriteLine("PASS FFmpeg RGB and box parity.");
        return evidence;
    }

    private static async Task VerifyEarlySamplingAsync(
        YoloModel model, FfmpegFixtureManifest manifest, CancellationToken cancellationToken)
    {
        const int target = 5;
        var phases = new FramePhases();
        await using var source = await FfmpegVideoSource.OpenFileAsync(
            manifest.MediaPath, ToOptions(manifest.Options), phases, cancellationToken);
        await using var session = model.CreateVideoSession();
        var sequence = new List<long>();
        await foreach (var item in session.ProcessAsync(
            source, new YoloVideoOptions
            {
                TargetFramesPerSecond = target,
                MaximumOwnedBytes = source.Info.Geometry.PixelExtentBytes,
            }, cancellationToken))
        {
            if (item.Frame is not { } result)
                continue;
            FfmpegFixtureManifestTests.Check(result.Frame.Geometry == source.Info.Geometry,
                "Public frame results retain the original decoded and display geometry.");
            sequence.Add(result.Frame.SequenceNumber);
            var expected = manifest.Frames[checked((int)result.Frame.SequenceNumber - 1)];
            if (manifest.Name is "h264-1080p" or "h265-1080p")
                CheckBoxes(result.Boxes, expected.Boxes, $"{manifest.Name} sampled frame {expected.Number}");
            FfmpegFixtureManifestTests.Check(
                result.Frame.PresentationTimestamp?.RawValue == expected.Pts &&
                result.Frame.PresentationTimestamp?.EpochValue == expected.EpochPts,
                "Early sampling preserves PTS and sequence gaps.");
        }
        var selected = manifest.Frames.GroupBy(frame =>
            frame.EpochPts!.Value * manifest.Timing.TimeBaseNumerator * target /
            manifest.Timing.TimeBaseDenominator).Select(group => (long)group.First().Number + 1);
        var stats = session.Statistics;
        if (System.Runtime.Intrinsics.X86.Avx2.IsSupported &&
            manifest.Name is "h264-1080p" or "h265-1080p")
        {
            FfmpegFixtureManifestTests.Check(stats.PeakOwnedBytes == stats.PeakOwnedFrames * 640L * 360 * 3,
                "The reservation and live owner use the compact RGB extent.");
        }
        FfmpegFixtureManifestTests.Check(sequence.SequenceEqual(selected) &&
            phases.Decoded == manifest.FrameCount && phases.Converted.SequenceEqual(sequence) &&
            stats.FramesRead == manifest.FrameCount &&
            stats.FramesDroppedByRate == manifest.FrameCount - sequence.Count &&
            stats.FramesProcessed == sequence.Count && stats.CurrentOwnedBytes == 0,
            "FFmpeg decodes every reference but converts only the selected presentation slots.");
    }

    private static async Task VerifyBackpressureDisposalAsync(
        FfmpegFixtureManifest manifest, YoloModel model, CancellationToken cancellationToken)
    {
        var phases = new FramePhases();
        await using var source = await FfmpegVideoSource.OpenFileAsync(
            manifest.MediaPath, ToOptions(manifest.Options), phases, cancellationToken);
        await using var session = model.CreateVideoSession();
        await using var iterator = session.ProcessAsync(source, cancellationToken: cancellationToken)
            .GetAsyncEnumerator(cancellationToken);
        FfmpegFixtureManifestTests.Check(await iterator.MoveNextAsync() &&
            iterator.Current.Transition?.Kind == YoloVideoReadKind.Connected, "Connected before frames.");
        await phases.SecondDecoded.Task.WaitAsync(TimeSpan.FromSeconds(10), cancellationToken);
        await session.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(10), cancellationToken);
        FfmpegFixtureManifestTests.Check(phases.Converted.Count == 1 &&
            session.Statistics.CurrentOwnedBytes == 0 && session.Statistics.CurrentOwnedFrames == 0,
            "Cancel during suspended admission releases both the queued RGB and pending AVFrame.");
    }

    private sealed class FramePhases : IFfmpegVideoPhaseObserver
    {
        internal int Decoded { get; private set; }
        internal List<long> Converted { get; } = [];
        internal TaskCompletionSource SecondDecoded { get; } =
            new(TaskCreationOptions.RunContinuationsAsynchronously);

        public void DecodeCompleted(long sequenceNumber, long elapsedTicks)
        {
            if (++Decoded == 2)
                SecondDecoded.TrySetResult();
        }

        public void ConvertCompleted(long sequenceNumber, long elapsedTicks) => Converted.Add(sequenceNumber);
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
