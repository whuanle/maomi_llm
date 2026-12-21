using System.Diagnostics;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class YoloVideoPairedBenchmark
{
    private const long RealModelLength = 12_836_451;
    private const string RealModelSha256 =
        "a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d";

    internal static Task RunAsync(string modelDirectory, string reportPath) =>
        RunCoreAsync(modelDirectory, reportPath, diagnostic: false);

    internal static Task RunRealModelDiagnosticAsync(
        string modelDirectory,
        string reportPath) =>
        RunCoreAsync(modelDirectory, reportPath, diagnostic: true);

    private static async Task RunCoreAsync(
        string modelDirectory,
        string reportPath,
        bool diagnostic)
    {
        long baseline = YoloVideoBenchmarkSupport.CurrentWorkingSet();
        using var support = YoloVideoBenchmarkSupport.Open(
            modelDirectory, requireFixtureModelBinding: !diagnostic);
        if (diagnostic)
        {
            Require(support.Model.Length == RealModelLength &&
                support.Model.Sha256 == RealModelSha256,
                "The real-model diagnostic requires the exact yolov8n model.");
        }
        using YoloModel model = YoloRuntime.Load(modelDirectory);
        var codecs = new List<YoloVideoPairedCodecReport>(2);
        foreach (string codec in new[] { "H264", "H265" })
        {
            YoloVideoBenchmarkFixture fixture = support.Fixture(codec);
            YoloVideoDirectFrame[] directFrames = await PreloadAndVerifyDirectAsync(
                model, fixture, diagnostic).ConfigureAwait(false);
            await WarmupAndVerifyVideoAsync(
                model, fixture, directFrames, diagnostic).ConfigureAwait(false);
            codecs.Add(await MeasureAsync(
                model, fixture, directFrames, diagnostic).ConfigureAwait(false));
            Console.WriteLine($"Measured {codec}: overhead={codecs[^1].OverheadPercent:F3}% pairs=60");
        }

        long end = YoloVideoBenchmarkSupport.CurrentWorkingSet();
        bool passed = codecs.All(item => item.OverheadPercent <= 20);
        string failedCodecs = string.Join(", ", codecs
            .Where(item => item.OverheadPercent > 20)
            .Select(item => item.Codec));
        var report = new YoloVideoBenchmarkReport
        {
            SchemaVersion = YoloVideoBenchmarkReport.CurrentSchemaVersion,
            Mode = diagnostic ? "real-model-paired-overhead" : "paired-overhead",
            EvidenceKind = diagnostic
                ? "diagnostic-direct-video-parity"
                : "frozen-fixture-qualification",
            RuntimeKind = support.Runtime.DynamicCodeSupported ? "ManagedJit" : "ManagedAot",
            TimestampUtc = DateTimeOffset.UtcNow.ToString("O"),
            Source = support.Source,
            Runtime = support.Runtime,
            Model = support.Model,
            Fixtures = support.FixtureEvidence("H264", "H265"),
            PairedCodecs = codecs.ToArray(),
            Contention = [],
            WorkingSet = YoloVideoBenchmarkSupport.WorkingSet(baseline, end),
            Passed = passed,
            PassFailReason = passed
                ? diagnostic
                    ? "Both codecs passed exact direct/video parity and the 20% overhead gate."
                    : "Both codecs passed frozen correctness and the 20% overhead gate."
                : failedCodecs + " exceeded the 20% video pipeline overhead gate.",
        };
        report.Write(reportPath, requirePassed: false);
        if (!passed)
        {
            throw new InvalidOperationException(
                "Paired benchmark failed; complete raw evidence was written to " + reportPath + ".");
        }
        Console.WriteLine(diagnostic
            ? "PASS real-model diagnostic: exact direct/video parity for 60 H.264 and H.265 pairs."
            : "PASS paired YOLO video benchmark: 60 pairs for H.264 and H.265.");
    }

    private static async Task<YoloVideoDirectFrame[]> PreloadAndVerifyDirectAsync(
        YoloModel model,
        YoloVideoBenchmarkFixture fixture,
        bool diagnostic)
    {
        await using FfmpegVideoSource source = await FfmpegVideoSource.OpenFileAsync(
            fixture.MediaPath, YoloVideoBenchmarkSupport.SourceOptions(fixture));
        fixture.VerifySourceInfo(source.Info);
        YoloVideoReadResult connected = await source.ReadAsync();
        Require(connected.Kind == YoloVideoReadKind.Connected,
            "The direct preload source emits Connected first.");
        using YoloSession session = model.CreateSession();
        var frames = new YoloVideoDirectFrame[60];
        for (int index = 0; index < frames.Length; index++)
        {
            YoloVideoReadResult read = await source.ReadAsync();
            Require(read.Kind == YoloVideoReadKind.Frame && read.Frame is not null &&
                read.Transition is null, "The direct preload emits an owned frame.");
            using YoloVideoFrame frame = read.Frame!;
            fixture.VerifyFrame(frame, index);
            byte[] pixels = frame.Pixels.ToArray();
            var image = new YoloImage(
                pixels,
                frame.Info.Geometry.DecodedWidth,
                frame.Info.Geometry.DecodedHeight,
                frame.Info.Geometry.StrideBytes);
            YoloBox[] boxes = session.Detect(in image);
            if (!diagnostic)
            {
                YoloVideoBenchmarkSupport.VerifyBoxes(
                    boxes, fixture.Frames[index].Boxes,
                    $"{fixture.Codec} direct preload frame {index}");
            }
            frames[index] = new(
                pixels,
                frame.Info.Geometry.DecodedWidth,
                frame.Info.Geometry.DecodedHeight,
                frame.Info.Geometry.StrideBytes,
                boxes);
        }
        Require((await source.ReadAsync()).Kind == YoloVideoReadKind.EndOfStream,
            "The direct preload reaches exact end of stream.");
        return frames;
    }

    private static async Task WarmupAndVerifyVideoAsync(
        YoloModel model,
        YoloVideoBenchmarkFixture fixture,
        IReadOnlyList<YoloVideoDirectFrame> directFrames,
        bool diagnostic)
    {
        await using FfmpegVideoSource inner = await FfmpegVideoSource.OpenFileAsync(
            fixture.MediaPath, YoloVideoBenchmarkSupport.SourceOptions(fixture));
        var source = new YoloVideoVerifyingSource(inner, fixture);
        await using YoloVideoSession session = YoloVideoSession.Create(model);
        int connected = 0;
        int frames = 0;
        await foreach (YoloVideoEvent item in session.ProcessAsync(source))
        {
            if (item.Kind == YoloVideoEventKind.Transition)
            {
                Require(item.Transition is { Kind: YoloVideoReadKind.Connected },
                    "The warmup emits one Connected transition.");
                connected++;
                continue;
            }
            Require(frames < fixture.Frames.Length && item.Frame is not null,
                "The warmup frame count remains bounded.");
            if (diagnostic)
            {
                YoloVideoBenchmarkSupport.VerifyBoxesExact(
                    item.Frame!.Boxes,
                    directFrames[frames].Boxes,
                    $"{fixture.Codec} diagnostic video warmup frame {frames}");
            }
            else
            {
                YoloVideoBenchmarkSupport.VerifyBoxes(
                    item.Frame!.Boxes,
                    fixture.Frames[frames].Boxes,
                    $"{fixture.Codec} video warmup frame {frames}");
            }
            frames++;
        }
        Require(connected == 1 && frames == 60 && source.EndOfStreamCount == 1,
            "The warmup consumes one fresh 60-frame fixture exactly once.");
        Require(session.Statistics.CurrentOwnedFrames == 0 &&
            session.Statistics.CurrentOwnedBytes == 0,
            "The warmup returns all owned frames.");
    }

    private static async Task<YoloVideoPairedCodecReport> MeasureAsync(
        YoloModel model,
        YoloVideoBenchmarkFixture fixture,
        IReadOnlyList<YoloVideoDirectFrame> directFrames,
        bool diagnostic)
    {
        var directObserver = new YoloVideoPhaseObserver();
        var videoObserver = new YoloVideoPhaseObserver();
        using YoloSession directSession = model.CreateSession(directObserver);
        await using YoloVideoSession videoSession = YoloVideoSession.Create(
            model, videoObserver, videoObserver);
        await using FfmpegVideoSource source = await FfmpegVideoSource.OpenFileAsync(
            fixture.MediaPath,
            YoloVideoBenchmarkSupport.SourceOptions(fixture),
            videoObserver);
        fixture.VerifySourceInfo(source.Info);
        await using IAsyncEnumerator<YoloVideoEvent> enumerator =
            videoSession.ProcessAsync(source).GetAsyncEnumerator();
        Require(await enumerator.MoveNextAsync() &&
            enumerator.Current.Kind == YoloVideoEventKind.Transition &&
            enumerator.Current.Transition is { Kind: YoloVideoReadKind.Connected },
            "The measured video path emits Connected first.");

        var pairs = new YoloVideoPairSample[60];
        var directTicks = new long[60];
        var videoTicks = new long[60];
        Stopwatch codecElapsed = Stopwatch.StartNew();
        for (int index = 0; index < 60; index++)
        {
            YoloVideoDetectionSample direct;
            YoloVideoDetectionSample video;
            if (index % 2 == 0)
            {
                direct = DetectDirect(
                    directSession, directFrames[index], fixture, index, diagnostic);
                video = await DetectVideoAsync(
                    enumerator, fixture, index, diagnostic).ConfigureAwait(false);
            }
            else
            {
                video = await DetectVideoAsync(
                    enumerator, fixture, index, diagnostic).ConfigureAwait(false);
                direct = DetectDirect(
                    directSession, directFrames[index], fixture, index, diagnostic);
            }
            if (diagnostic)
            {
                YoloVideoBenchmarkSupport.VerifyBoxesExact(
                    video.Boxes, direct.Boxes,
                    $"{fixture.Codec} diagnostic measured pair {index}");
            }
            directTicks[index] = direct.ElapsedTicks;
            videoTicks[index] = video.ElapsedTicks;
            pairs[index] = new()
            {
                PairNumber = index,
                DirectFrameNumber = index,
                VideoFrameNumber = index,
                ExecutionOrder = index % 2 == 0 ? "DirectFirst" : "VideoFirst",
                DirectDetectTicks = direct.ElapsedTicks,
                VideoProcessingTicks = video.ElapsedTicks,
            };
        }
        Require(!await enumerator.MoveNextAsync(),
            "The measured video path ends immediately after frame 60.");
        codecElapsed.Stop();
        YoloVideoOwnershipEvidence ownership =
            YoloVideoBenchmarkSupport.CaptureOwnership(videoSession.Statistics);
        Require(ownership.Validate(), "The paired run releases every owned frame.");
        double[] directPercentiles = directTicks.Select(item => (double)item).ToArray();
        double[] videoPercentiles = videoTicks.Select(item => (double)item).ToArray();
        double overhead = YoloVideoBenchmarkReport.CalculateOverheadPercent(
            directTicks, videoTicks);
        return new()
        {
            Codec = fixture.Codec,
            RuntimeKind = System.Runtime.CompilerServices.RuntimeFeature
                .IsDynamicCodeSupported ? "ManagedJit" : "ManagedAot",
            PairCount = 60,
            DirectSampleCount = 60,
            PublicProcessingTimingField = "ProcessingDuration",
            Pairs = pairs,
            DirectDetectTicks = directTicks,
            VideoProcessingTicks = videoTicks,
            VideoPhases = YoloVideoBenchmarkSupport.VideoPhases(videoObserver),
            DirectPhases = YoloVideoBenchmarkSupport.DirectPhases(directObserver),
            Ownership = ownership,
            DirectP50Ticks = YoloVideoBenchmarkReport.Percentile(directPercentiles, 50),
            DirectP95Ticks = YoloVideoBenchmarkReport.Percentile(directPercentiles, 95),
            DirectP99Ticks = YoloVideoBenchmarkReport.Percentile(directPercentiles, 99),
            VideoP50Ticks = YoloVideoBenchmarkReport.Percentile(videoPercentiles, 50),
            VideoP95Ticks = YoloVideoBenchmarkReport.Percentile(videoPercentiles, 95),
            VideoP99Ticks = YoloVideoBenchmarkReport.Percentile(videoPercentiles, 99),
            OverheadPercent = overhead,
            ElapsedTicks = codecElapsed.Elapsed.Ticks,
        };
    }

    private static YoloVideoDetectionSample DetectDirect(
        YoloSession session,
        YoloVideoDirectFrame frame,
        YoloVideoBenchmarkFixture fixture,
        int index,
        bool diagnostic)
    {
        var image = new YoloImage(
            frame.Pixels, frame.Width, frame.Height, frame.StrideBytes);
        long started = Stopwatch.GetTimestamp();
        YoloBox[] boxes = session.Detect(in image);
        long elapsed = Stopwatch.GetElapsedTime(started, Stopwatch.GetTimestamp()).Ticks;
        if (diagnostic)
        {
            YoloVideoBenchmarkSupport.VerifyBoxesExact(
                boxes, frame.Boxes,
                $"{fixture.Codec} diagnostic direct frame {index}");
        }
        else
        {
            YoloVideoBenchmarkSupport.VerifyBoxes(
                boxes, fixture.Frames[index].Boxes,
                $"{fixture.Codec} measured direct frame {index}");
        }
        return new(elapsed, boxes);
    }

    private static async Task<YoloVideoDetectionSample> DetectVideoAsync(
        IAsyncEnumerator<YoloVideoEvent> enumerator,
        YoloVideoBenchmarkFixture fixture,
        int index,
        bool diagnostic)
    {
        Require(await enumerator.MoveNextAsync() &&
            enumerator.Current.Kind == YoloVideoEventKind.Frame &&
            enumerator.Current.Frame is not null,
            $"{fixture.Codec} measured video frame {index} is present.");
        YoloVideoFrameResult frame = enumerator.Current.Frame!;
        Require(frame.Frame.SequenceNumber == index + 1,
            "The measured video frame sequence is contiguous.");
        if (!diagnostic)
        {
            YoloVideoBenchmarkSupport.VerifyBoxes(
                frame.Boxes, fixture.Frames[index].Boxes,
                $"{fixture.Codec} measured video frame {index}");
        }
        Require(frame.ProcessingDuration.Ticks > 0,
            "The public ProcessingDuration sample is positive.");
        return new(frame.ProcessingDuration.Ticks, frame.Boxes);
    }

    private static void Require(bool condition, string message) =>
        YoloVideoBenchmarkSupport.Require(condition, message);
}

internal sealed record YoloVideoDetectionSample(
    long ElapsedTicks,
    YoloBox[] Boxes);

internal sealed class YoloVideoVerifyingSource(
    FfmpegVideoSource source,
    YoloVideoBenchmarkFixture fixture) : IYoloVideoSource
{
    private int _frames;
    internal int EndOfStreamCount { get; private set; }

    public YoloVideoSourceInfo Info => source.Info;

    public async ValueTask<YoloVideoReadResult> ReadAsync(
        CancellationToken cancellationToken = default)
    {
        YoloVideoReadResult result = await source.ReadAsync(cancellationToken);
        if (result.Kind == YoloVideoReadKind.Frame)
        {
            YoloVideoBenchmarkSupport.Require(_frames < fixture.Frames.Length,
                "The correctness source emitted no extra frames.");
            fixture.VerifyFrame(result.Frame!, _frames++);
        }
        else if (result.Kind == YoloVideoReadKind.EndOfStream)
        {
            EndOfStreamCount++;
        }
        return result;
    }

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}
