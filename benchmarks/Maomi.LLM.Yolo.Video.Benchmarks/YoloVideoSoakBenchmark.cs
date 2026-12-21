using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class YoloVideoSoakBenchmark
{
    private const long RealModelLength = 12_836_451;
    private const string RealModelSha256 =
        "a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d";
    private const int FramesPerPass = 60;
    private const int ReferencePasses = 1;
    private const int AttemptHandleCount = 5;

    internal static async Task RunAsync(
        string modelDirectory,
        int durationSeconds,
        string reportPath)
    {
        if (durationSeconds <= 0)
            throw new ArgumentOutOfRangeException(nameof(durationSeconds));

        long baselineWorkingSet = YoloVideoBenchmarkSupport.CurrentWorkingSet();
        using var support = YoloVideoBenchmarkSupport.Open(
            modelDirectory, requireFixtureModelBinding: false);
        Require(support.Model.Length == RealModelLength &&
            support.Model.Sha256 == RealModelSha256,
            "The soak requires the exact real yolov8n model.");
        Require(support.Runtime.DynamicCodeSupported,
            "The soak is a managed JIT qualification run.");

        using YoloModel model = YoloRuntime.Load(modelDirectory);
        YoloVideoBenchmarkFixture fixture = support.Fixture("H264");
        var videoOptions = new YoloVideoOptions();
        var accumulator = new YoloVideoSoakAccumulator();
        YoloVideoSoakPassResult reference = await RunPassAsync(
            model, fixture, videoOptions, referenceBoxes: null).ConfigureAwait(false);
        accumulator.Add(reference);
        Require(reference.Boxes.All(item => item is not null),
            "The reference pass records every H.264 frame result.");
        YoloBox[][] referenceBoxes = reference.Boxes.Select(item => item!).ToArray();

        var requestedDuration = TimeSpan.FromSeconds(durationSeconds);
        Stopwatch elapsed = Stopwatch.StartNew();
        TimeSpan lastProgress = TimeSpan.Zero;
        int completedPasses = 0;
        long measuredFrames = 0;
        while (elapsed.Elapsed < requestedDuration)
        {
            YoloVideoSoakPassResult pass = await RunPassAsync(
                model, fixture, videoOptions, referenceBoxes).ConfigureAwait(false);
            accumulator.Add(pass);
            completedPasses++;
            measuredFrames += pass.ProcessedFrames;

            if (elapsed.Elapsed - lastProgress >= TimeSpan.FromSeconds(30))
            {
                lastProgress = elapsed.Elapsed;
                Console.WriteLine(
                    $"Soak progress: elapsed={elapsed.Elapsed.TotalSeconds:F3}s " +
                    $"passes={completedPasses} frames={measuredFrames}");
            }
        }
        elapsed.Stop();

        long endWorkingSet = YoloVideoBenchmarkSupport.CurrentWorkingSet();
        YoloVideoOwnershipEvidence ownership = accumulator.Ownership();
        Require(ownership.Validate(), "The soak releases all owned frame memory.");
        bool passed = completedPasses > 0 &&
            measuredFrames == checked(completedPasses * FramesPerPass) &&
            elapsed.Elapsed >= requestedDuration &&
            accumulator.StaleDetectFrames == 0 &&
            accumulator.TerminalRetries == 0 &&
            accumulator.LeakedHandles == 0 &&
            accumulator.FalseDeadlineReleases == 0 &&
            accumulator.OwnershipCapExcesses == 0;
        string failureReason = passed
            ? "Managed JIT H.264 soak met the elapsed-duration and lifecycle gates."
            : accumulator.FailureReason(elapsed.Elapsed, requestedDuration);
        var report = new YoloVideoSoakReport
        {
            SchemaVersion = YoloVideoSoakReport.CurrentSchemaVersion,
            Mode = "soak",
            EvidenceKind = "real-model-h264-soak",
            RuntimeKind = "ManagedJit",
            TimestampUtc = DateTimeOffset.UtcNow.ToString("O"),
            RequestedDurationSeconds = durationSeconds,
            DurationSeconds = elapsed.Elapsed.TotalSeconds,
            Source = support.Source,
            Runtime = support.Runtime,
            Model = support.Model,
            Fixtures = support.FixtureEvidence("H264"),
            ReferencePasses = ReferencePasses,
            CompletedPasses = completedPasses,
            FreshSourceOpens = completedPasses + ReferencePasses,
            FreshSessionOpens = completedPasses + ReferencePasses,
            FramesProcessed = measuredFrames,
            FrameResultsCompared = measuredFrames,
            NativeHandlesChecked = checked(
                (completedPasses + ReferencePasses) * AttemptHandleCount),
            MaximumQueuedFrames = videoOptions.MaximumQueuedFrames,
            MaximumOwnedFrames = checked(videoOptions.MaximumQueuedFrames + 1),
            MaximumOwnedBytes = videoOptions.MaximumOwnedBytes,
            Ownership = ownership,
            StaleDetectFrames = accumulator.StaleDetectFrames,
            TerminalRetries = accumulator.TerminalRetries,
            LeakedHandles = accumulator.LeakedHandles,
            FalseDeadlineReleases = accumulator.FalseDeadlineReleases,
            OwnershipCapExcesses = accumulator.OwnershipCapExcesses,
            WorkingSet = YoloVideoBenchmarkSupport.WorkingSet(
                baselineWorkingSet, endWorkingSet),
            Passed = passed,
            PassFailReason = failureReason,
        };
        report.Write(reportPath, requirePassed: false);
        if (!passed)
        {
            throw new InvalidOperationException(
                "YOLO video soak failed; complete raw evidence was written to " +
                reportPath + ".");
        }
        Console.WriteLine(
            $"PASS YOLO video soak: duration={report.DurationSeconds:F3}s " +
            $"passes={completedPasses} frames={measuredFrames}");
    }

    private static async Task<YoloVideoSoakPassResult> RunPassAsync(
        YoloModel model,
        YoloVideoBenchmarkFixture fixture,
        YoloVideoOptions options,
        IReadOnlyList<YoloBox[]>? referenceBoxes)
    {
        await using FfmpegVideoSource source = await FfmpegVideoSource.OpenFileAsync(
            fixture.MediaPath,
            YoloVideoBenchmarkSupport.SourceOptions(fixture)).ConfigureAwait(false);
        fixture.VerifySourceInfo(source.Info);
        FfmpegVideoSource.FfmpegAttemptHandles handles =
            source.CaptureAttemptHandlesForTest();
        var verifyingSource = new YoloVideoSoakSource(source, fixture);
        var probe = new YoloVideoSoakProbe();
        YoloVideoSession session = YoloVideoSession.Create(model, probe);
        var boxes = new YoloBox[]?[FramesPerPass];
        var staleFrames = new HashSet<int>();
        int connected = 0;
        int processed = 0;
        YoloVideoStatistics statistics;
        try
        {
            await foreach (YoloVideoEvent item in session.ProcessAsync(
                verifyingSource, options).ConfigureAwait(false))
            {
                if (item.Kind == YoloVideoEventKind.Transition)
                {
                    YoloVideoSourceTransition transition = item.Transition!.Value;
                    if (transition.Kind == YoloVideoReadKind.Connected &&
                        connected == 0)
                    {
                        connected++;
                    }
                    else
                    {
                        verifyingSource.RecordUnexpectedTransition();
                    }
                    continue;
                }

                YoloVideoFrameResult frame = item.Frame ?? throw
                    new InvalidOperationException("A frame event is missing its result.");
                int index = processed;
                if (frame.Frame.SequenceNumber != index + 1)
                    staleFrames.Add(index);
                Require(index < FramesPerPass,
                    "The soak pass emitted no more than 60 frame results.");
                boxes[index] = frame.Boxes.ToArray();
                if (referenceBoxes is not null &&
                    !frame.Boxes.SequenceEqual(referenceBoxes[index]))
                {
                    staleFrames.Add(index);
                }
                processed++;
            }
            statistics = session.Statistics;
        }
        finally
        {
            await session.DisposeAsync().ConfigureAwait(false);
        }

        Require(connected == 1 && processed == FramesPerPass &&
            verifyingSource.EndOfStreamCount == 1,
            "The soak pass consumes one fresh 60-frame H.264 fixture exactly once.");
        Require(statistics.FramesRead == FramesPerPass &&
            statistics.FramesSelected == FramesPerPass &&
            statistics.FramesProcessed == FramesPerPass &&
            statistics.FramesDroppedByRate == 0 &&
            statistics.FramesDroppedByQueue == 0 &&
            statistics.FramesDroppedByAge == 0 &&
            statistics.FramesDroppedByReconnect == 0 &&
            statistics.DecodeFailures == 0 &&
            statistics.ReconnectAttempts == 0 &&
            statistics.Reconnects == 0,
            "The soak pass has exact H.264 frame, drop, decode, and retry counters.");
        probe.AddStaleFrames(staleFrames, FramesPerPass);
        int terminalRetries = checked(
            verifyingSource.ReadsAfterTerminal +
            verifyingSource.UnexpectedTransitions +
            (int)statistics.ReconnectAttempts);
        int falseDeadlineReleases = checked((int)Math.Max(
            0,
            statistics.FramesSelected - statistics.FramesProcessed));
        int ownershipCapExcesses =
            (statistics.PeakOwnedFrames > options.MaximumQueuedFrames + 1 ? 1 : 0) +
            (statistics.PeakOwnedBytes > options.MaximumOwnedBytes ? 1 : 0);

        await source.DisposeAsync().ConfigureAwait(false);
        int leakedHandles = CountOpenHandles(handles) +
            (source.HasAttemptForTest ? 1 : 0);
        return new(
            boxes,
            processed,
            staleFrames.Count,
            terminalRetries,
            leakedHandles,
            falseDeadlineReleases,
            ownershipCapExcesses,
            statistics);
    }

    private static int CountOpenHandles(
        FfmpegVideoSource.FfmpegAttemptHandles handles) =>
        (handles.Format.IsClosed ? 0 : 1) +
        (handles.Codec.IsClosed ? 0 : 1) +
        (handles.Packet.IsClosed ? 0 : 1) +
        (handles.Frame.IsClosed ? 0 : 1) +
        (handles.Interrupt.IsClosed ? 0 : 1);

    private static void Require(bool condition, string message) =>
        YoloVideoBenchmarkSupport.Require(condition, message);

    private sealed class YoloVideoSoakAccumulator
    {
        internal int StaleDetectFrames { get; private set; }
        internal int TerminalRetries { get; private set; }
        internal int LeakedHandles { get; private set; }
        internal int FalseDeadlineReleases { get; private set; }
        internal int OwnershipCapExcesses { get; private set; }
        private int PeakOwnedFrames { get; set; }
        private long PeakOwnedBytes { get; set; }
        private int CurrentOwnedFrames { get; set; }
        private long CurrentOwnedBytes { get; set; }

        internal void Add(YoloVideoSoakPassResult pass)
        {
            StaleDetectFrames += pass.StaleDetectFrames;
            TerminalRetries += pass.TerminalRetries;
            LeakedHandles += pass.LeakedHandles;
            FalseDeadlineReleases += pass.FalseDeadlineReleases;
            OwnershipCapExcesses += pass.OwnershipCapExcesses;
            PeakOwnedFrames = Math.Max(PeakOwnedFrames, pass.Statistics.PeakOwnedFrames);
            PeakOwnedBytes = Math.Max(PeakOwnedBytes, pass.Statistics.PeakOwnedBytes);
            CurrentOwnedFrames += pass.Statistics.CurrentOwnedFrames;
            CurrentOwnedBytes += pass.Statistics.CurrentOwnedBytes;
        }

        internal YoloVideoOwnershipEvidence Ownership() => new()
        {
            PeakOwnedFrames = PeakOwnedFrames,
            PeakOwnedBytes = PeakOwnedBytes,
            CurrentOwnedFrames = CurrentOwnedFrames,
            CurrentOwnedBytes = CurrentOwnedBytes,
        };

        internal string FailureReason(TimeSpan elapsed, TimeSpan requested) =>
            $"elapsed={elapsed.TotalSeconds:F3}s requested={requested.TotalSeconds:F3}s; " +
            $"stale={StaleDetectFrames}; terminalRetries={TerminalRetries}; " +
            $"leakedHandles={LeakedHandles}; " +
            $"falseDeadlineReleases={FalseDeadlineReleases}; " +
            $"ownershipCapExcesses={OwnershipCapExcesses}.";
    }
}

internal sealed class YoloVideoSoakSource : IYoloVideoSource
{
    private readonly FfmpegVideoSource _source;
    private readonly YoloVideoBenchmarkFixture _fixture;
    private bool _terminal;

    internal YoloVideoSoakSource(
        FfmpegVideoSource source,
        YoloVideoBenchmarkFixture fixture)
    {
        _source = source;
        _fixture = fixture;
    }

    internal int EndOfStreamCount { get; private set; }
    internal int ReadsAfterTerminal { get; private set; }
    internal int UnexpectedTransitions { get; private set; }
    public YoloVideoSourceInfo Info => _source.Info;

    public async ValueTask<YoloVideoReadResult> ReadAsync(
        CancellationToken cancellationToken = default)
    {
        if (_terminal)
            ReadsAfterTerminal++;
        YoloVideoReadResult result = await _source.ReadAsync(cancellationToken);
        if (result.Kind == YoloVideoReadKind.Frame)
        {
            long sequence = result.Frame!.Info.SequenceNumber;
            _fixture.VerifyFrame(result.Frame, checked((int)(sequence - 1)));
        }
        else if (result.Kind == YoloVideoReadKind.EndOfStream)
        {
            _terminal = true;
            EndOfStreamCount++;
        }
        return result;
    }

    internal void RecordUnexpectedTransition() => UnexpectedTransitions++;

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}

internal sealed class YoloVideoSoakProbe : IYoloVideoSessionProbe
{
    private readonly List<long> _borrowed = [];
    private readonly List<long> _beforeDetect = [];
    private readonly List<long> _afterDetect = [];

    public void BorrowedImageView(
        long sequenceNumber,
        int width,
        int height,
        int strideBytes) => _borrowed.Add(sequenceNumber);

    public void BeforeDetect(long sequenceNumber) => _beforeDetect.Add(sequenceNumber);

    public void AfterDetect(long sequenceNumber) => _afterDetect.Add(sequenceNumber);

    public void BeforeActiveFrameDispose(long sequenceNumber)
    {
    }

    internal void AddStaleFrames(HashSet<int> staleFrames, int expectedFrames)
    {
        AddMismatches(_borrowed, staleFrames, expectedFrames);
        AddMismatches(_beforeDetect, staleFrames, expectedFrames);
        AddMismatches(_afterDetect, staleFrames, expectedFrames);
    }

    private static void AddMismatches(
        IReadOnlyList<long> sequences,
        HashSet<int> staleFrames,
        int expectedFrames)
    {
        int count = Math.Max(expectedFrames, sequences.Count);
        for (int index = 0; index < count; index++)
        {
            if (index >= sequences.Count || sequences[index] != index + 1)
                staleFrames.Add(index);
        }
    }
}

internal sealed record YoloVideoSoakPassResult(
    YoloBox[]?[] Boxes,
    int ProcessedFrames,
    int StaleDetectFrames,
    int TerminalRetries,
    int LeakedHandles,
    int FalseDeadlineReleases,
    int OwnershipCapExcesses,
    YoloVideoStatistics Statistics);

internal sealed record YoloVideoSoakReport
{
    internal const int CurrentSchemaVersion = 1;

    public required int SchemaVersion { get; init; }
    public required string Mode { get; init; }
    public required string EvidenceKind { get; init; }
    public required string RuntimeKind { get; init; }
    public required string TimestampUtc { get; init; }
    public required int RequestedDurationSeconds { get; init; }
    public required double DurationSeconds { get; init; }
    public required YoloVideoSourceEvidence Source { get; init; }
    public required YoloVideoRuntimeEvidence Runtime { get; init; }
    public required YoloVideoModelEvidence Model { get; init; }
    public required YoloVideoFixtureEvidence[] Fixtures { get; init; }
    public required int ReferencePasses { get; init; }
    public required int CompletedPasses { get; init; }
    public required int FreshSourceOpens { get; init; }
    public required int FreshSessionOpens { get; init; }
    public required long FramesProcessed { get; init; }
    public required long FrameResultsCompared { get; init; }
    public required int NativeHandlesChecked { get; init; }
    public required int MaximumQueuedFrames { get; init; }
    public required int MaximumOwnedFrames { get; init; }
    public required long MaximumOwnedBytes { get; init; }
    public required YoloVideoOwnershipEvidence Ownership { get; init; }
    public required int StaleDetectFrames { get; init; }
    public required int TerminalRetries { get; init; }
    public required int LeakedHandles { get; init; }
    public required int FalseDeadlineReleases { get; init; }
    public required int OwnershipCapExcesses { get; init; }
    public required YoloVideoWorkingSetEvidence WorkingSet { get; init; }
    public required bool Passed { get; init; }
    public required string PassFailReason { get; init; }

    internal void Validate(bool requirePassed = true)
    {
        Require(SchemaVersion == CurrentSchemaVersion &&
            Mode == "soak" && EvidenceKind == "real-model-h264-soak",
            "The soak schema, mode, and evidence kind are exact.");
        Require(RuntimeKind == "ManagedJit", "The soak runtime is managed JIT.");
        Runtime.Validate(RuntimeKind);
        Source.Validate();
        Model.Validate();
        Require(Fixtures.Length == 1 && Fixtures[0].Codec == "H264",
            "The soak contains one fresh H.264 fixture.");
        Fixtures[0].Validate();
        Require(RequestedDurationSeconds > 0 && DurationSeconds > 0 &&
            DurationSeconds >= RequestedDurationSeconds,
            "The measured soak duration meets the requested elapsed duration.");
        Require(ReferencePasses == 1 && CompletedPasses > 0 &&
            FreshSourceOpens == ReferencePasses + CompletedPasses &&
            FreshSessionOpens == ReferencePasses + CompletedPasses,
            "Every soak pass uses a fresh file source and one-shot session.");
        long expectedFrames = checked((long)CompletedPasses * 60);
        Require(FramesProcessed == expectedFrames &&
            FrameResultsCompared == expectedFrames,
            "Every measured H.264 frame result is compared exactly once.");
        Require(NativeHandlesChecked == checked(
                (ReferencePasses + CompletedPasses) * 5),
            "All native attempt handles are checked for closure.");
        Require(MaximumQueuedFrames > 0 && MaximumOwnedFrames > MaximumQueuedFrames &&
            MaximumOwnedBytes > 0 && Ownership.Validate(),
            "The ownership cap and final ownership evidence are valid.");
        Require(MaximumOwnedFrames == checked(MaximumQueuedFrames + 1) &&
            Ownership.PeakOwnedFrames <= MaximumOwnedFrames &&
            Ownership.PeakOwnedBytes <= MaximumOwnedBytes,
            "The measured ownership peaks remain within both caps.");
        Require(StaleDetectFrames >= 0 && TerminalRetries >= 0 &&
            LeakedHandles >= 0 && FalseDeadlineReleases >= 0 &&
            OwnershipCapExcesses >= 0,
            "All soak lifecycle counters are nonnegative.");
        WorkingSet.Validate();
        Require(PassFailReason.Length != 0,
            "The soak includes a pass/fail reason.");
        bool calculatedPassed = StaleDetectFrames == 0 &&
            TerminalRetries == 0 && LeakedHandles == 0 &&
            FalseDeadlineReleases == 0 && OwnershipCapExcesses == 0;
        Require(Passed == calculatedPassed,
            "The soak pass flag agrees with every lifecycle counter.");
        if (requirePassed)
            Require(Passed, PassFailReason);
    }

    internal void Write(string path, bool requirePassed = true)
    {
        Validate(requirePassed);
        string fullPath = Path.GetFullPath(path);
        string? directory = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);
        string json = JsonSerializer.Serialize(
            this, YoloVideoBenchmarkJson.Default.YoloVideoSoakReport);
        File.WriteAllText(fullPath, json + Environment.NewLine);
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException(message);
    }
}
