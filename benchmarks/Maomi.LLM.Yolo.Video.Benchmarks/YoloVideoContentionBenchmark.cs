using System.Diagnostics;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class YoloVideoContentionBenchmark
{
    internal static async Task RunAsync(string modelDirectory, string reportPath)
    {
        long baseline = YoloVideoBenchmarkSupport.CurrentWorkingSet();
        using var support = YoloVideoBenchmarkSupport.Open(modelDirectory);
        using YoloModel model = YoloRuntime.Load(modelDirectory);
        YoloVideoBenchmarkFixture fixture = support.Fixture("H264");
        var rows = new List<YoloVideoContentionReport>(3);
        foreach (int streamCount in new[] { 1, 2, 4 })
            rows.Add(await MeasureAsync(model, fixture, streamCount).ConfigureAwait(false));
        long end = YoloVideoBenchmarkSupport.CurrentWorkingSet();
        var report = new YoloVideoBenchmarkReport
        {
            SchemaVersion = YoloVideoBenchmarkReport.CurrentSchemaVersion,
            EvidenceKind = "frozen-fixture-contention",
            Mode = "contention",
            RuntimeKind = support.Runtime.DynamicCodeSupported ? "ManagedJit" : "ManagedAot",
            TimestampUtc = DateTimeOffset.UtcNow.ToString("O"),
            Source = support.Source,
            Runtime = support.Runtime,
            Model = support.Model,
            Fixtures = support.FixtureEvidence("H264"),
            PairedCodecs = [],
            Contention = rows.ToArray(),
            WorkingSet = YoloVideoBenchmarkSupport.WorkingSet(baseline, end),
            Passed = true,
            PassFailReason = "Fresh H.264 contention streams processed exactly 60/120/240 frames.",
        };
        report.Write(reportPath);
        Console.WriteLine("PASS contention benchmark: exact 60/120/240 H.264 frames.");
    }

    private static async Task<YoloVideoContentionReport> MeasureAsync(
        YoloModel model,
        YoloVideoBenchmarkFixture fixture,
        int streamCount)
    {
        var sources = new FfmpegVideoSource[streamCount];
        var sessions = new YoloVideoSession[streamCount];
        var observers = new YoloVideoPhaseObserver[streamCount];
        try
        {
            for (int stream = 0; stream < streamCount; stream++)
            {
                observers[stream] = new YoloVideoPhaseObserver();
                sources[stream] = await FfmpegVideoSource.OpenFileAsync(
                    fixture.MediaPath,
                    YoloVideoBenchmarkSupport.SourceOptions(fixture),
                    observers[stream]).ConfigureAwait(false);
                fixture.VerifySourceInfo(sources[stream].Info);
                sessions[stream] = YoloVideoSession.Create(
                    model, observers[stream], observers[stream]);
            }

            var gate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            Task[] runs = Enumerable.Range(0, streamCount)
                .Select(stream => ProcessStreamAsync(
                    sessions[stream], sources[stream], fixture, stream, gate.Task))
                .ToArray();
            Stopwatch elapsed = Stopwatch.StartNew();
            gate.TrySetResult();
            await Task.WhenAll(runs).ConfigureAwait(false);
            elapsed.Stop();

            YoloVideoStatistics[] statistics = sessions.Select(item => item.Statistics).ToArray();
            YoloVideoOwnershipEvidence ownership =
                YoloVideoBenchmarkSupport.CaptureOwnership(statistics);
            YoloVideoBenchmarkSupport.Require(ownership.Validate(),
                "The contention lane releases every owned frame.");
            int expectedFrames = checked(streamCount * 60);
            double throughput = expectedFrames / elapsed.Elapsed.TotalSeconds;
            return new()
            {
                Codec = "H264",
                RuntimeKind = System.Runtime.CompilerServices.RuntimeFeature
                    .IsDynamicCodeSupported ? "ManagedJit" : "ManagedAot",
                StreamCount = streamCount,
                FramesPerStream = 60,
                TotalProcessedFrames = expectedFrames,
                DirectSampleCount = 0,
                ElapsedTicks = elapsed.Elapsed.Ticks,
                ThroughputFramesPerSecond = throughput,
                VideoPhases = YoloVideoBenchmarkSupport.VideoPhases(observers),
                Ownership = ownership,
            };
        }
        finally
        {
            for (int stream = sessions.Length - 1; stream >= 0; stream--)
            {
                if (sessions[stream] is not null)
                    await sessions[stream].DisposeAsync().ConfigureAwait(false);
            }
            for (int stream = sources.Length - 1; stream >= 0; stream--)
            {
                if (sources[stream] is not null)
                    await sources[stream].DisposeAsync().ConfigureAwait(false);
            }
        }
    }

    private static async Task ProcessStreamAsync(
        YoloVideoSession session,
        FfmpegVideoSource source,
        YoloVideoBenchmarkFixture fixture,
        int stream,
        Task startGate)
    {
        await startGate.ConfigureAwait(false);
        int connected = 0;
        int frames = 0;
        await foreach (YoloVideoEvent item in session.ProcessAsync(source))
        {
            if (item.Kind == YoloVideoEventKind.Transition)
            {
                YoloVideoBenchmarkSupport.Require(
                    item.Transition is { Kind: YoloVideoReadKind.Connected },
                    "The contention stream emits one Connected transition.");
                connected++;
                continue;
            }
            YoloVideoBenchmarkSupport.Require(frames < 60 && item.Frame is not null,
                "The contention stream emits no extra frames.");
            YoloVideoBenchmarkSupport.VerifyBoxes(
                item.Frame!.Boxes,
                fixture.Frames[frames].Boxes,
                $"Contention stream {stream} frame {frames}");
            frames++;
        }
        YoloVideoBenchmarkSupport.Require(connected == 1 && frames == 60 &&
            session.Statistics.FramesProcessed == 60,
            "The contention stream consumes exactly 60 frames and no transitions recur.");
    }
}
