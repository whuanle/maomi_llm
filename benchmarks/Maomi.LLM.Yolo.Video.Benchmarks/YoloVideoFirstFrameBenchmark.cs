using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class YoloVideoFirstFrameBenchmark
{
    private const long RealModelLength = 12_836_451;
    private const string RealModelSha256 =
        "a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d";
    internal const long FirstDetectionMaximumTicks = TimeSpan.TicksPerSecond;

    internal static async Task RunAsync(
        string modelDirectory,
        string reportPath,
        int maximumSeconds)
    {
        if (maximumSeconds is <= 0 or > 180)
            throw new ArgumentOutOfRangeException(nameof(maximumSeconds));

        long baselineWorkingSet = YoloVideoBenchmarkSupport.CurrentWorkingSet();
        using var support = YoloVideoBenchmarkSupport.Open(
            modelDirectory, requireFixtureModelBinding: false);
        Require(support.Model.Length == RealModelLength &&
            support.Model.Sha256 == RealModelSha256,
            "The first-frame probe requires the exact yolov8n model.");

        var total = Stopwatch.StartNew();
        using var deadline = new CancellationTokenSource(
            TimeSpan.FromSeconds(maximumSeconds));
        var report = new YoloVideoFirstFrameReport
        {
            SchemaVersion = YoloVideoFirstFrameReport.CurrentSchemaVersion,
            Mode = "real-model-first-frame",
            EvidenceKind = "real-model-h264-first-frame",
            RuntimeKind = support.Runtime.DynamicCodeSupported
                ? "ManagedJit"
                : "ManagedAot",
            TimestampUtc = DateTimeOffset.UtcNow.ToString("O"),
            MaximumSeconds = maximumSeconds,
            Source = support.Source,
            Runtime = support.Runtime,
            Model = support.Model,
            Fixtures = support.FixtureEvidence("H264"),
            LastCompletedPhase = "none",
            ActivePhase = "model-load",
            Completed = false,
            DeadlineExceeded = false,
            TerminatedByDeadline = false,
            Passed = false,
            PassFailReason = "Probe in progress: model load.",
        };

        YoloModel? model = null;
        FfmpegVideoSource? source = null;
        YoloVideoSession? session = null;
        IAsyncEnumerator<YoloVideoEvent>? enumerator = null;
        try
        {
            WriteProgress(report, reportPath, total.Elapsed.Ticks);
            long phaseStarted = Stopwatch.GetTimestamp();
            model = YoloRuntime.Load(modelDirectory, deadline.Token);
            report.ModelLoadTicks = PhaseElapsedTicks(phaseStarted);
            CompletePhase(report, reportPath, total, "model-load", "source-open");

            var observer = new YoloVideoPhaseObserver();
            YoloVideoBenchmarkFixture fixture = support.Fixture("H264");
            phaseStarted = Stopwatch.GetTimestamp();
            source = await FfmpegVideoSource.OpenFileAsync(
                fixture.MediaPath,
                YoloVideoBenchmarkSupport.SourceOptions(fixture),
                observer,
                deadline.Token).ConfigureAwait(false);
            fixture.VerifySourceInfo(source.Info);
            report.SourceOpenTicks = PhaseElapsedTicks(phaseStarted);
            CompletePhase(report, reportPath, total, "source-open", "connected");

            var firstFrameSource = new YoloVideoFirstFrameSource(source, fixture);
            phaseStarted = Stopwatch.GetTimestamp();
            session = YoloVideoSession.Create(model, observer, observer);
            enumerator = session.ProcessAsync(
                firstFrameSource,
                cancellationToken: deadline.Token).GetAsyncEnumerator();
            Require(await enumerator.MoveNextAsync().ConfigureAwait(false) &&
                enumerator.Current.Kind == YoloVideoEventKind.Transition &&
                enumerator.Current.Transition is { Kind: YoloVideoReadKind.Connected },
                "The first-frame probe emits Connected first.");
            report.ConnectedAfterSourceOpenTicks = PhaseElapsedTicks(phaseStarted);
            CompletePhase(report, reportPath, total, "connected", "first-detection");

            phaseStarted = Stopwatch.GetTimestamp();
            Require(await enumerator.MoveNextAsync().ConfigureAwait(false) &&
                enumerator.Current.Kind == YoloVideoEventKind.Frame &&
                enumerator.Current.Frame is not null,
                "The first-frame probe emits one detection frame.");
            YoloVideoFrameResult frame = enumerator.Current.Frame!;
            Require(frame.Frame.SequenceNumber == 1,
                "The first detection uses frame sequence 1.");
            Require(frame.ProcessingDuration.Ticks > 0,
                "The first detection has positive public processing timing.");
            report.FirstDetectionAfterConnectedTicks = PhaseElapsedTicks(phaseStarted);
            report.PublicProcessingTicks = frame.ProcessingDuration.Ticks;
            report.FrameSequenceNumber = frame.Frame.SequenceNumber;
            report.BoxCount = frame.Boxes.Length;
            report.TotalElapsedTicks = total.Elapsed.Ticks;
            report.VideoPhases = YoloVideoBenchmarkSupport.VideoPhases(observer);
            CompletePhase(report, reportPath, total, "first-detection", null);

            await enumerator.DisposeAsync().ConfigureAwait(false);
            enumerator = null;
            YoloVideoStatistics statistics = session.Statistics;
            await session.DisposeAsync().ConfigureAwait(false);
            session = null;
            await source.DisposeAsync().ConfigureAwait(false);
            source = null;

            Require(firstFrameSource.VerifiedFrames == 1,
                "The first-frame source verifies exactly one H.264 frame.");
            report.Ownership = YoloVideoBenchmarkSupport.CaptureOwnership(statistics);
            report.WorkingSet = YoloVideoBenchmarkSupport.WorkingSet(
                baselineWorkingSet,
                YoloVideoBenchmarkSupport.CurrentWorkingSet());
            report.Completed = true;
            report.ActivePhase = null;
            report.Passed = report.FirstDetectionAfterConnectedTicks <
                FirstDetectionMaximumTicks &&
                !report.DeadlineExceeded;
            report.PassFailReason = report.Passed
                ? "The bounded first frame completed below the one-second detection gate."
                : "The bounded first frame completed at or above the one-second detection gate.";
            WriteProgress(report, reportPath, total.Elapsed.Ticks);

            if (!report.Passed)
            {
                throw new InvalidOperationException(
                    "The bounded first-frame detection gate failed; raw evidence was written to " +
                    reportPath + ".");
            }
            Console.WriteLine(
                $"PASS YOLO video AOT first frame: model={TicksToSeconds(report.ModelLoadTicks):F3}s " +
                $"source={TicksToSeconds(report.SourceOpenTicks):F3}s " +
                $"connected={TicksToSeconds(report.ConnectedAfterSourceOpenTicks):F3}s " +
                $"detect={TicksToSeconds(report.FirstDetectionAfterConnectedTicks):F3}s");
        }
        catch (OperationCanceledException) when (deadline.IsCancellationRequested)
        {
            report.DeadlineExceeded = true;
            report.ActivePhase ??= "deadline";
            report.PassFailReason =
                $"The first-frame probe exceeded its {maximumSeconds}-second deadline.";
            WriteProgress(report, reportPath, total.Elapsed.Ticks);
            throw;
        }
        catch (Exception error)
        {
            report.PassFailReason = "Probe failed: " + error.Message;
            WriteProgress(report, reportPath, total.Elapsed.Ticks);
            throw;
        }
        finally
        {
            if (enumerator is not null)
                await enumerator.DisposeAsync().ConfigureAwait(false);
            if (session is not null)
                await session.DisposeAsync().ConfigureAwait(false);
            if (source is not null)
                await source.DisposeAsync().ConfigureAwait(false);
            model?.Dispose();
        }
    }

    private static long PhaseElapsedTicks(long started) =>
        Stopwatch.GetElapsedTime(started, Stopwatch.GetTimestamp()).Ticks;

    private static double TicksToSeconds(long? ticks) =>
        TimeSpan.FromTicks(ticks ?? 0).TotalSeconds;

    private static void CompletePhase(
        YoloVideoFirstFrameReport report,
        string reportPath,
        Stopwatch total,
        string completed,
        string? next)
    {
        report.LastCompletedPhase = completed;
        report.ActivePhase = next;
        report.PassFailReason = next is null
            ? "Probe checkpoint reached: first detection."
            : "Probe in progress: " + next + ".";
        WriteProgress(report, reportPath, total.Elapsed.Ticks);
        Console.WriteLine(
            $"First-frame progress: completed={completed} elapsed={total.Elapsed.TotalSeconds:F3}s");
    }

    private static void WriteProgress(
        YoloVideoFirstFrameReport report,
        string path,
        long elapsedTicks)
    {
        report.TotalElapsedTicks = elapsedTicks;
        report.DurationSeconds = TimeSpan.FromTicks(elapsedTicks).TotalSeconds;
        report.Write(path);
    }

    private static void Require(bool condition, string message) =>
        YoloVideoBenchmarkSupport.Require(condition, message);
}

internal sealed class YoloVideoFirstFrameSource : IYoloVideoSource
{
    private readonly FfmpegVideoSource _source;
    private readonly YoloVideoBenchmarkFixture _fixture;

    internal YoloVideoFirstFrameSource(
        FfmpegVideoSource source,
        YoloVideoBenchmarkFixture fixture)
    {
        _source = source;
        _fixture = fixture;
    }

    internal int VerifiedFrames { get; private set; }
    internal int EndOfStreamCount { get; private set; }
    public YoloVideoSourceInfo Info => _source.Info;

    public async ValueTask<YoloVideoReadResult> ReadAsync(
        CancellationToken cancellationToken = default)
    {
        if (VerifiedFrames != 0)
        {
            EndOfStreamCount++;
            if (EndOfStreamCount != 1)
                throw new InvalidOperationException("The first-frame source is read after terminal.");
            return YoloVideoReadResult.EndOfStream;
        }

        YoloVideoReadResult result = await _source.ReadAsync(cancellationToken);
        if (result.Kind == YoloVideoReadKind.Frame)
        {
            _fixture.VerifyFrame(result.Frame!, 0);
            VerifiedFrames++;
        }
        return result;
    }

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}

internal sealed record YoloVideoFirstFrameReport
{
    internal const int CurrentSchemaVersion = 1;

    public required int SchemaVersion { get; init; }
    public required string Mode { get; init; }
    public required string EvidenceKind { get; init; }
    public required string RuntimeKind { get; init; }
    public required string TimestampUtc { get; init; }
    public required int MaximumSeconds { get; init; }
    public required YoloVideoSourceEvidence Source { get; init; }
    public required YoloVideoRuntimeEvidence Runtime { get; init; }
    public required YoloVideoModelEvidence Model { get; init; }
    public required YoloVideoFixtureEvidence[] Fixtures { get; init; }
    public long? ModelLoadTicks { get; set; }
    public long? SourceOpenTicks { get; set; }
    public long? ConnectedAfterSourceOpenTicks { get; set; }
    public long? FirstDetectionAfterConnectedTicks { get; set; }
    public long? PublicProcessingTicks { get; set; }
    public long? TotalElapsedTicks { get; set; }
    public double DurationSeconds { get; set; }
    public long? FrameSequenceNumber { get; set; }
    public int? BoxCount { get; set; }
    public YoloVideoPhaseEvidence? VideoPhases { get; set; }
    public YoloVideoOwnershipEvidence? Ownership { get; set; }
    public YoloVideoWorkingSetEvidence? WorkingSet { get; set; }
    public required string LastCompletedPhase { get; set; }
    public required string? ActivePhase { get; set; }
    public required bool Completed { get; set; }
    public required bool DeadlineExceeded { get; set; }
    public required bool TerminatedByDeadline { get; set; }
    public required bool Passed { get; set; }
    public required string PassFailReason { get; set; }

    internal void Validate()
    {
        Require(SchemaVersion == CurrentSchemaVersion &&
            Mode == "real-model-first-frame" &&
            EvidenceKind == "real-model-h264-first-frame",
            "The first-frame schema, mode, and evidence kind are exact.");
        Require(RuntimeKind is "ManagedJit" or "ManagedAot",
            "The first-frame runtime kind is explicit.");
        Runtime.Validate(RuntimeKind);
        if (RuntimeKind == "ManagedAot")
            Require(Runtime.InstructionSet == "native",
                "The AOT first-frame probe records the native instruction set.");
        Source.Validate();
        Model.Validate();
        Require(Fixtures.Length == 1 && Fixtures[0].Codec == "H264",
            "The first-frame probe binds one H.264 fixture.");
        Fixtures[0].Validate();
        Require(MaximumSeconds is > 0 and <= 180 &&
            TotalElapsedTicks >= 0 && DurationSeconds >= 0,
            "The first-frame report has a bounded elapsed duration.");
        Require(PassFailReason.Length != 0,
            "The first-frame report includes a pass/fail reason.");

        long?[] phases =
        [
            ModelLoadTicks,
            SourceOpenTicks,
            ConnectedAfterSourceOpenTicks,
            FirstDetectionAfterConnectedTicks,
        ];
        Require(phases.Where(item => item is not null).All(item => item > 0),
            "Completed first-frame phases have positive timing.");
        Require(PhasesArePrefix(phases),
            "The first-frame phase checkpoints are contiguous.");
        Require(!Completed || (phases.All(item => item is not null) &&
            PublicProcessingTicks > 0 && FrameSequenceNumber == 1 &&
            BoxCount >= 0 && VideoPhases is not null &&
            Ownership is { } ownership && ownership.Validate() &&
            WorkingSet is { } workingSet),
            "The completed first-frame report includes all timing and ownership evidence.");
        if (VideoPhases is not null)
            VideoPhases.Validate(1);
        WorkingSet?.Validate();
        if (Completed)
        {
            bool calculatedPassed = !DeadlineExceeded &&
                !TerminatedByDeadline &&
                FirstDetectionAfterConnectedTicks <
                    YoloVideoFirstFrameBenchmark.FirstDetectionMaximumTicks;
            Require(Passed == calculatedPassed,
                "The first-frame pass flag agrees with the one-second gate and deadline.");
        }
        else
        {
            Require(!Passed, "An incomplete first-frame report cannot pass.");
        }
    }

    internal void Write(string path)
    {
        Validate();
        string fullPath = Path.GetFullPath(path);
        string? directory = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);
        string temporaryPath = fullPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            string json = JsonSerializer.Serialize(
                this, YoloVideoBenchmarkJson.Default.YoloVideoFirstFrameReport);
            File.WriteAllText(temporaryPath, json + Environment.NewLine);
            File.Move(temporaryPath, fullPath, overwrite: true);
        }
        finally
        {
            if (File.Exists(temporaryPath))
                File.Delete(temporaryPath);
        }
    }

    private static bool PhasesArePrefix(long?[] phases)
    {
        bool missing = false;
        foreach (long? phase in phases)
        {
            if (phase is null)
                missing = true;
            else if (missing)
                return false;
        }
        return true;
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException(message);
    }
}
