using System.Text.Json;
using System.Text.Json.Serialization;

internal sealed class YoloVideoBenchmarkReport
{
    internal const int CurrentSchemaVersion = 1;

    public required int SchemaVersion { get; init; }
    public required string Mode { get; init; }
    public required string EvidenceKind { get; init; }
    public required string RuntimeKind { get; init; }
    public required string TimestampUtc { get; init; }
    public required YoloVideoSourceEvidence Source { get; init; }
    public required YoloVideoRuntimeEvidence Runtime { get; init; }
    public required YoloVideoModelEvidence Model { get; init; }
    public required YoloVideoFixtureEvidence[] Fixtures { get; set; }
    public required YoloVideoPairedCodecReport[] PairedCodecs { get; init; }
    public required YoloVideoContentionReport[] Contention { get; set; }
    public required YoloVideoWorkingSetEvidence WorkingSet { get; init; }
    public required bool Passed { get; set; }
    public required string PassFailReason { get; set; }

    internal static double CalculateOverheadPercent(long[] directTicks, long[] videoTicks)
    {
        if (directTicks.Length == 0 || directTicks.Length != videoTicks.Length)
            throw new InvalidOperationException("The paired sample arrays must be nonempty and equal.");
        long directTotal = checked(directTicks.Sum(value => value));
        long videoTotal = checked(videoTicks.Sum(value => value));
        if (directTotal <= 0)
            throw new InvalidOperationException("The direct sample total must be positive.");
        return 100 * (videoTotal / (double)directTotal - 1);
    }

    internal static double Percentile(double[] values, double percentile)
    {
        if (values.Length == 0 || percentile is <= 0 or > 100 ||
            values.Any(double.IsNaN))
        {
            throw new ArgumentOutOfRangeException(nameof(percentile));
        }
        double[] sorted = values.Order().ToArray();
        int index = checked((int)Math.Ceiling(percentile / 100 * sorted.Length) - 1);
        return sorted[index];
    }

    internal void Validate() => Validate(requirePassed: true);

    internal void Validate(bool requirePassed)
    {
        Require(SchemaVersion == CurrentSchemaVersion, "The report schema is current.");
        Require(RuntimeKind is "ManagedJit" or "ManagedAot",
            "The report identifies one managed runtime kind.");
        Source.Validate();
        Runtime.Validate(RuntimeKind);
        Model.Validate();
        Require(Fixtures.Length != 0, "The report includes fixture evidence.");
        foreach (YoloVideoFixtureEvidence fixture in Fixtures)
            fixture.Validate();
        WorkingSet.Validate();
        Require(PassFailReason.Length != 0, "The report includes a pass/fail reason.");
        if (requirePassed)
            Require(Passed, PassFailReason);

        if (Mode == "paired-overhead")
        {
            ValidatePaired(requirePassed, "frozen-fixture-qualification");
            return;
        }
        if (Mode == "real-model-paired-overhead")
        {
            Require(Model.IsRealYolov8n(),
                "The real-model paired report binds the exact yolov8n model.");
            ValidatePaired(requirePassed, "diagnostic-direct-video-parity");
            return;
        }
        if (Mode == "contention")
        {
            ValidateContention();
            return;
        }
        throw new InvalidOperationException("The benchmark report mode is unsupported.");
    }

    internal void Write(string path, bool requirePassed = true)
    {
        Validate(requirePassed);
        string fullPath = Path.GetFullPath(path);
        string? directory = Path.GetDirectoryName(fullPath);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);
        string json = JsonSerializer.Serialize(this, YoloVideoBenchmarkJson.Default.YoloVideoBenchmarkReport);
        File.WriteAllText(fullPath, json + Environment.NewLine);
    }

    private void ValidatePaired(bool requirePassed, string evidenceKind)
    {
        Require(EvidenceKind == evidenceKind, "The paired report evidence kind is explicit.");
        Require(Contention.Length == 0, "A paired report contains no contention rows.");
        Require(Fixtures.Length == 2, "A paired report contains exactly two fixtures.");
        Require(PairedCodecs.Length == 2, "A paired report contains H.264 and H.265 rows.");
        Require(PairedCodecs.Select(item => item.Codec).Distinct(StringComparer.Ordinal)
            .Order(StringComparer.Ordinal).SequenceEqual(["H264", "H265"]),
            "The paired report contains one row per codec.");
        Require(Fixtures.Select(item => item.Codec).Distinct(StringComparer.Ordinal)
            .Order(StringComparer.Ordinal).SequenceEqual(["H264", "H265"]),
            "The paired report binds both codec fixtures.");
        foreach (YoloVideoPairedCodecReport codec in PairedCodecs)
            codec.Validate(RuntimeKind, requirePassed);
        Require(Passed == PairedCodecs.All(item => item.OverheadPercent <= 20),
            "The paired pass flag agrees with both 20% gates.");
    }

    private void ValidateContention()
    {
        Require(EvidenceKind == "frozen-fixture-contention",
            "The contention report identifies frozen qualification evidence.");
        Require(PairedCodecs.Length == 0, "A contention report contains no paired rows.");
        Require(Fixtures.Length == 1, "A contention report contains one fresh H.264 fixture.");
        Require(Fixtures.All(item => item.Codec == "H264"),
            "Contention uses only fresh H.264 inputs.");
        int[] expectedStreams = [1, 2, 4];
        int[] expectedFrames = [60, 120, 240];
        Require(Contention.Select(item => item.StreamCount).SequenceEqual(expectedStreams),
            "Contention contains exact 1/2/4-stream rows in order.");
        for (int index = 0; index < Contention.Length; index++)
            Contention[index].Validate(RuntimeKind, expectedFrames[index]);
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException(message);
    }

    internal static void RequireHash(string value, string description)
    {
        if (value.Length != 64 || !value.All(character =>
                (character >= '0' && character <= '9') ||
                (character >= 'a' && character <= 'f') ||
                (character >= 'A' && character <= 'F')))
        {
            throw new InvalidOperationException(description + " is missing or malformed.");
        }
    }
}

internal sealed class YoloVideoSourceEvidence
{
    public required string SourceLockPath { get; set; }
    public required long SourceLockLength { get; set; }
    public required string SourceLockSha256 { get; set; }
    public required string VendorManifestPath { get; set; }
    public required long VendorManifestLength { get; set; }
    public required string VendorManifestSha256 { get; set; }
    public required string PackageId { get; set; }
    public required string PackageVersion { get; set; }
    public required string PackagePath { get; set; }
    public required long PackageLength { get; set; }
    public required string PackageSha256 { get; set; }
    public required long RidPayloadLength { get; set; }
    public required string RidPayloadSha256 { get; set; }

    internal void Validate()
    {
        Require(SourceLockPath.Length != 0 && SourceLockLength > 0,
            "The source lock length is present.");
        Require(VendorManifestPath.Length != 0 && VendorManifestLength > 0,
            "The vendor manifest length is present.");
        Require(PackageId.Length != 0 && PackageVersion.Length != 0 &&
            PackagePath.Length != 0 && PackageLength > 0 && RidPayloadLength > 0,
            "The managed package identity is present.");
        YoloVideoBenchmarkReport.RequireHash(SourceLockSha256, "The source-lock hash");
        YoloVideoBenchmarkReport.RequireHash(VendorManifestSha256, "The vendor-manifest hash");
        YoloVideoBenchmarkReport.RequireHash(PackageSha256, "The package hash");
        YoloVideoBenchmarkReport.RequireHash(RidPayloadSha256, "The RID payload hash");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException(message);
    }
}

internal sealed class YoloVideoModelEvidence
{
    internal const long RealYolov8nLength = 12_836_451;
    internal const string RealYolov8nSha256 =
        "a8f4aed72b690cfd6d36c35025d5360dea85ec58d9c0c1ed450a8054461e751d";

    public required string Path { get; set; }
    public required long Length { get; set; }
    public required string Sha256 { get; set; }

    internal void Validate()
    {
        if (Path.Length == 0 || Length <= 0)
            throw new InvalidOperationException("The model length and path are present.");
        YoloVideoBenchmarkReport.RequireHash(Sha256, "The model hash");
    }

    internal bool IsRealYolov8n() => Length == RealYolov8nLength &&
        Sha256.Equals(RealYolov8nSha256, StringComparison.OrdinalIgnoreCase);
}

internal sealed class YoloVideoRuntimeEvidence
{
    public required string Framework { get; init; }
    public required string OperatingSystem { get; init; }
    public required string Architecture { get; init; }
    public required string Rid { get; init; }
    public required string SdkVersion { get; init; }
    public required string IlcVersion { get; init; }
    public string? InstructionSet { get; init; }
    public bool? Avx2Supported { get; init; }
    public bool? FmaSupported { get; init; }
    public int? VectorFloatCount { get; init; }
    public required string Cpu { get; init; }
    public required int LogicalProcessors { get; init; }
    public required bool DynamicCodeSupported { get; init; }
    public required bool ServerGc { get; init; }
    public required string GcConfiguration { get; init; }

    internal void Validate(string runtimeKind, bool requirePassed = true)
    {
        if (Framework.Length == 0 || OperatingSystem.Length == 0 || Architecture.Length == 0 ||
            Rid is not ("win-x64" or "linux-x64") ||
            SdkVersion.Length == 0 || IlcVersion.Length == 0 ||
            Cpu.Length == 0 || LogicalProcessors <= 0 || GcConfiguration.Length == 0)
        {
            throw new InvalidOperationException("The runtime environment evidence is incomplete.");
        }
        if (runtimeKind is not ("ManagedJit" or "ManagedAot"))
            throw new InvalidOperationException("The report runtime kind is unsupported.");
        bool expectedDynamicCode = runtimeKind == "ManagedJit";
        if (DynamicCodeSupported != expectedDynamicCode)
            throw new InvalidOperationException("The report mixes JIT and AOT runtime metadata.");
        bool hasAnyInstructionSetEvidence = InstructionSet is not null ||
            Avx2Supported.HasValue || FmaSupported.HasValue || VectorFloatCount.HasValue;
        bool hasCompleteInstructionSetEvidence = !string.IsNullOrEmpty(InstructionSet) &&
            Avx2Supported.HasValue && FmaSupported.HasValue &&
            VectorFloatCount is > 0;
        if (hasAnyInstructionSetEvidence && !hasCompleteInstructionSetEvidence)
            throw new InvalidOperationException("The instruction-set evidence group is partial.");
        if (runtimeKind == "ManagedAot" && !hasCompleteInstructionSetEvidence)
            throw new InvalidOperationException("The AOT instruction-set evidence group is missing.");
        if (!hasAnyInstructionSetEvidence)
            return;
        string expectedInstructionSet = expectedDynamicCode
            ? "not-applicable-managed-jit"
            : "native";
        if (InstructionSet != expectedInstructionSet)
            throw new InvalidOperationException("The report instruction-set evidence is inconsistent.");
    }
}

internal sealed class YoloVideoFixtureEvidence
{
    public required string Codec { get; set; }
    public required string MediaPath { get; set; }
    public required long MediaLength { get; set; }
    public required string MediaSha256 { get; set; }
    public required long ManifestLength { get; set; }
    public required string ManifestSha256 { get; set; }
    public required int FrameCount { get; set; }

    internal void Validate()
    {
        if (Codec is not ("H264" or "H265") || MediaPath.Length == 0 || MediaLength <= 0 ||
            ManifestLength <= 0 || FrameCount != 60)
        {
            throw new InvalidOperationException("The fixture identity evidence is incomplete.");
        }
        YoloVideoBenchmarkReport.RequireHash(MediaSha256, "The fixture media hash");
        YoloVideoBenchmarkReport.RequireHash(ManifestSha256, "The fixture manifest hash");
    }
}

internal sealed class YoloVideoPairedCodecReport
{
    public required string Codec { get; set; }
    public required string RuntimeKind { get; set; }
    public required int PairCount { get; set; }
    public required int DirectSampleCount { get; set; }
    public required string PublicProcessingTimingField { get; set; }
    public required YoloVideoPairSample[] Pairs { get; set; }
    public required long[] DirectDetectTicks { get; set; }
    public required long[] VideoProcessingTicks { get; set; }
    public required YoloVideoPhaseEvidence VideoPhases { get; set; }
    public required YoloVideoYoloPhaseEvidence DirectPhases { get; set; }
    public required YoloVideoOwnershipEvidence Ownership { get; set; }
    public required double DirectP50Ticks { get; set; }
    public required double DirectP95Ticks { get; set; }
    public required double DirectP99Ticks { get; set; }
    public required double VideoP50Ticks { get; set; }
    public required double VideoP95Ticks { get; set; }
    public required double VideoP99Ticks { get; set; }
    public required double OverheadPercent { get; set; }
    public required long ElapsedTicks { get; set; }

    internal void Validate(string runtimeKind, bool requirePassed = true)
    {
        Require(Codec is "H264" or "H265" && RuntimeKind == runtimeKind,
            "The codec runtime kind matches the top-level runtime kind.");
        Require(PairCount == 60 && DirectSampleCount == 60 && Pairs.Length == 60 &&
            DirectDetectTicks.Length == 60 && VideoProcessingTicks.Length == 60,
            "The paired sample count is exactly 60 direct/video pairs.");
        Require(PublicProcessingTimingField == "ProcessingDuration",
            "Video samples use only the public ProcessingDuration timing field.");
        Require(ElapsedTicks > 0 && Ownership.Validate(), "The paired elapsed and ownership evidence is valid.");
        for (int index = 0; index < Pairs.Length; index++)
        {
            YoloVideoPairSample pair = Pairs[index];
            Require(pair.PairNumber == index &&
                pair.DirectFrameNumber == index && pair.VideoFrameNumber == index,
                "Every pair is used exactly once in frame order.");
            Require(pair.ExecutionOrder == (index % 2 == 0 ? "DirectFirst" : "VideoFirst"),
                "Pair execution alternates direct-first and video-first.");
            Require(pair.DirectDetectTicks == DirectDetectTicks[index] &&
                pair.VideoProcessingTicks == VideoProcessingTicks[index],
                "Pair rows agree with the aggregate timing arrays.");
        }
        Require(Pairs.Select(item => item.PairNumber).Distinct().Count() == 60,
            "No pair number is reused.");
        Require(DirectDetectTicks.All(value => value > 0) &&
            VideoProcessingTicks.All(value => value > 0),
            "All paired timing samples are positive.");
        VideoPhases.Validate(60);
        DirectPhases.Validate(60);
        ValidatePercentiles(DirectDetectTicks, DirectP50Ticks, DirectP95Ticks, DirectP99Ticks);
        ValidatePercentiles(VideoProcessingTicks, VideoP50Ticks, VideoP95Ticks, VideoP99Ticks);
        double calculated = YoloVideoBenchmarkReport.CalculateOverheadPercent(
            DirectDetectTicks, VideoProcessingTicks);
        Require(Math.Abs(OverheadPercent - calculated) <= 0.0000001,
            "The paired overhead value matches the exact sum ratio.");
        if (requirePassed)
            Require(OverheadPercent <= 20,
                $"Codec {Codec} exceeded 20% video pipeline overhead.");
    }

    private static void ValidatePercentiles(long[] ticks, double p50, double p95, double p99)
    {
        double[] values = ticks.Select(value => (double)value).ToArray();
        Require(Math.Abs(p50 - YoloVideoBenchmarkReport.Percentile(values, 50)) < 0.0000001,
            "The P50 value uses nearest rank.");
        Require(Math.Abs(p95 - YoloVideoBenchmarkReport.Percentile(values, 95)) < 0.0000001,
            "The P95 value uses nearest rank.");
        Require(Math.Abs(p99 - YoloVideoBenchmarkReport.Percentile(values, 99)) < 0.0000001,
            "The P99 value uses nearest rank.");
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException(message);
    }
}

internal sealed class YoloVideoPairSample
{
    public required int PairNumber { get; set; }
    public required int DirectFrameNumber { get; set; }
    public required int VideoFrameNumber { get; set; }
    public required string ExecutionOrder { get; set; }
    public required long DirectDetectTicks { get; set; }
    public required long VideoProcessingTicks { get; set; }
}

internal sealed class YoloVideoPhaseEvidence
{
    public required long[] DemuxDecodeTicks { get; set; }
    public required long[] ConvertTicks { get; set; }
    public required long[] QueueWaitAndAgeTicks { get; set; }
    public required long[] BorrowedAndPreprocessTicks { get; set; }
    public required long[] InferenceTicks { get; set; }
    public required long[] PostprocessTicks { get; set; }

    internal void Validate(int expectedCount)
    {
        long[][] arrays =
        [DemuxDecodeTicks, ConvertTicks, QueueWaitAndAgeTicks,
            BorrowedAndPreprocessTicks, InferenceTicks, PostprocessTicks];
        if (arrays.Any(array => array.Length != expectedCount || array.Any(value => value < 0)))
            throw new InvalidOperationException("The six phase arrays are complete and nonnegative.");
    }
}

internal sealed class YoloVideoYoloPhaseEvidence
{
    public required long[] PreprocessTicks { get; init; }
    public required long[] InferenceTicks { get; init; }
    public required long[] PostprocessTicks { get; init; }

    internal void Validate(int expectedCount)
    {
        long[][] arrays = [PreprocessTicks, InferenceTicks, PostprocessTicks];
        if (arrays.Any(array => array.Length != expectedCount || array.Any(value => value < 0)))
            throw new InvalidOperationException("The direct detection phase arrays are complete.");
    }
}

internal sealed class YoloVideoOwnershipEvidence
{
    public required int PeakOwnedFrames { get; init; }
    public required long PeakOwnedBytes { get; init; }
    public required int CurrentOwnedFrames { get; init; }
    public required long CurrentOwnedBytes { get; init; }

    internal bool Validate() => PeakOwnedFrames > 0 && PeakOwnedBytes > 0 &&
        PeakOwnedFrames >= CurrentOwnedFrames &&
        PeakOwnedBytes >= CurrentOwnedBytes && CurrentOwnedFrames == 0 &&
        CurrentOwnedBytes == 0;
}

internal sealed class YoloVideoWorkingSetEvidence
{
    public required long BaselineBytes { get; init; }
    public required long PeakBytes { get; init; }
    public required long EndBytes { get; init; }

    internal void Validate()
    {
        if (BaselineBytes <= 0 || PeakBytes < BaselineBytes || EndBytes <= 0 ||
            PeakBytes < EndBytes)
            throw new InvalidOperationException("The working-set evidence is incomplete.");
    }
}

internal sealed class YoloVideoContentionReport
{
    public required string Codec { get; init; }
    public required string RuntimeKind { get; init; }
    public required int StreamCount { get; init; }
    public required int FramesPerStream { get; init; }
    public required int TotalProcessedFrames { get; init; }
    public required int DirectSampleCount { get; init; }
    public required long ElapsedTicks { get; init; }
    public required double ThroughputFramesPerSecond { get; init; }
    public required YoloVideoPhaseEvidence VideoPhases { get; init; }
    public required YoloVideoOwnershipEvidence Ownership { get; init; }

    internal void Validate(string runtimeKind, int expectedFrames)
    {
        if (Codec != "H264" || RuntimeKind != runtimeKind || FramesPerStream != 60 ||
            TotalProcessedFrames != expectedFrames || DirectSampleCount != 0 || ElapsedTicks <= 0 ||
            !Ownership.Validate())
        {
            throw new InvalidOperationException("The contention row violates the exact frame gate.");
        }
        double expectedThroughput = TotalProcessedFrames /
            TimeSpan.FromTicks(ElapsedTicks).TotalSeconds;
        if (Math.Abs(ThroughputFramesPerSecond - expectedThroughput) > 0.0000001)
            throw new InvalidOperationException("The contention throughput formula is incorrect.");
        VideoPhases.Validate(expectedFrames);
    }
}

internal sealed record YoloVideoTimeoutReport
{
    internal const int CurrentSchemaVersion = 1;

    public required int SchemaVersion { get; init; }
    public required string Mode { get; init; }
    public required string EvidenceKind { get; init; }
    public required string RuntimeKind { get; init; }
    public required bool Passed { get; init; }
    public required string Status { get; init; }
    public required string Command { get; init; }
    public required string ModelPath { get; init; }
    public required long ModelLength { get; init; }
    public required string ModelSha256 { get; init; }
    public required int ProcessId { get; init; }
    public required string StartedAtLocal { get; init; }
    public required YoloVideoTimeoutObservation LastAliveObservation { get; init; }
    public required string ConfirmedAbsentAtLocal { get; init; }
    public int? ExitCode { get; init; }
    public required string? LastCompletedCodec { get; init; }
    public required string ReportPath { get; init; }
    public required bool ReportCreated { get; init; }
    public required string Reason { get; init; }
    public string? TimestampUtc { get; init; }
    public double? ElapsedSeconds { get; init; }
    public int? MaximumSeconds { get; init; }
    public YoloVideoTimeoutProcessEvidence[]? ProcessTree { get; init; }
    public bool? KillAttempted { get; init; }
    public bool? KillCompleted { get; init; }
    public bool? RootWaitCompleted { get; init; }
    public bool? OutputDrainCompleted { get; init; }
    public bool? CleanupSucceeded { get; init; }
    public string[]? WatchdogDiagnostics { get; init; }

    internal void Validate()
    {
        bool realModel = Mode == "real-model-paired-overhead" &&
            EvidenceKind == "real-model-diagnostic-timeout";
        bool qualification = Mode == "paired-overhead" &&
            EvidenceKind == "frozen-fixture-qualification-timeout";
        Require(SchemaVersion == CurrentSchemaVersion &&
            (realModel || qualification) && RuntimeKind == "ManagedAot" && !Passed,
            "The timeout schema, mode, runtime, evidence kind, and pass flag are exact.");
        Require(Status is "terminated-by-external-hard-cutoff" or
            "exited-after-external-hard-cutoff" or
            "external-hard-cutoff-cleanup-failed" or
            "watchdog-cleanup-failed",
            "The timeout status identifies an external hard cutoff.");
        Require(Command.Length != 0 && ModelPath.Length != 0 && ReportPath.Length != 0 &&
            Reason.Length != 0 && ProcessId > 0,
            "The timeout process and report identity are present.");
        if (realModel)
        {
            Require(ModelLength == YoloVideoModelEvidence.RealYolov8nLength &&
                ModelSha256.Equals(YoloVideoModelEvidence.RealYolov8nSha256,
                    StringComparison.OrdinalIgnoreCase),
                "The timeout binds the exact real yolov8n model.");
        }
        else
        {
            Require(ModelLength > 0, "The qualification timeout binds a model length.");
            YoloVideoBenchmarkReport.RequireHash(ModelSha256, "The timeout model hash");
        }
        Require(DateTimeOffset.TryParse(StartedAtLocal, out DateTimeOffset startedAt) &&
            DateTimeOffset.TryParse(ConfirmedAbsentAtLocal, out DateTimeOffset confirmedAt) &&
            confirmedAt >= startedAt,
            "The timeout process observation timestamps are valid.");
        LastAliveObservation.Validate();
        Require(LastCompletedCodec is null or "H264" or "H265",
            "The timeout codec checkpoint is explicit.");

        bool hasCurrentDeadlineFields = TimestampUtc is not null ||
            ElapsedSeconds.HasValue || MaximumSeconds.HasValue;
        bool hasCurrentCleanupFields = ProcessTree is not null || KillAttempted.HasValue ||
            KillCompleted.HasValue || RootWaitCompleted.HasValue ||
            OutputDrainCompleted.HasValue || CleanupSucceeded.HasValue ||
            WatchdogDiagnostics is not null;
        bool hasAllCurrentDeadlineFields = !string.IsNullOrEmpty(TimestampUtc) &&
            ElapsedSeconds.HasValue && MaximumSeconds.HasValue;
        if (hasCurrentDeadlineFields != hasCurrentCleanupFields ||
            hasCurrentDeadlineFields && !hasAllCurrentDeadlineFields)
            throw new InvalidOperationException("The timeout deadline evidence is partial.");
        if (hasAllCurrentDeadlineFields)
        {
            Require(DateTimeOffset.TryParse(TimestampUtc, out _),
                "The timeout UTC timestamp is valid.");
            Require(MaximumSeconds is > 0 and <= 300 &&
                (Status == "watchdog-cleanup-failed" || ElapsedSeconds >= MaximumSeconds),
                "The timeout elapsed evidence meets the 300-second cap.");
            Require(string.Equals(Path.GetExtension(ModelPath), ".onnx",
                StringComparison.OrdinalIgnoreCase),
                "The watchdog model path identifies the exact ONNX file.");
            Require(ProcessTree is { Length: > 0 } &&
                KillAttempted.HasValue && KillCompleted.HasValue &&
                RootWaitCompleted.HasValue && OutputDrainCompleted.HasValue &&
                CleanupSucceeded.HasValue && WatchdogDiagnostics is not null,
                "The current timeout report includes complete watchdog cleanup evidence.");
            YoloVideoTimeoutProcessEvidence[] processTree = ProcessTree!;
            string[] watchdogDiagnostics = WatchdogDiagnostics!;
            foreach (YoloVideoTimeoutProcessEvidence process in processTree)
                process.Validate();
            Require(processTree.Count(process => process.Role == "root") == 1 &&
                processTree.Any(process => process.Role == "root" &&
                    process.ProcessId == ProcessId) &&
                processTree.Select(process => (process.ProcessId, process.StartedAtUtc))
                    .Distinct().Count() == processTree.Length,
                "The timeout process tree contains one unique root identity.");
            bool allProcessesAbsent = processTree.All(process => process.TerminationConfirmed);
            Require(CleanupSucceeded == (RootWaitCompleted == true &&
                OutputDrainCompleted == true && allProcessesAbsent),
                "The watchdog cleanup flag agrees with every recorded exit gate.");
            Require(RootWaitCompleted == ExitCode.HasValue,
                "The timeout exit-code evidence agrees with the root wait result.");
            Require(KillAttempted != true || KillCompleted.HasValue,
                "Every attempted tree kill records whether its task completed.");
            if (CleanupSucceeded == true)
            {
                Require(Status is "terminated-by-external-hard-cutoff" or
                    "exited-after-external-hard-cutoff",
                    "A clean timeout names the external cutoff outcome.");
            }
            else
            {
                Require(Status is "external-hard-cutoff-cleanup-failed" or
                    "watchdog-cleanup-failed" && watchdogDiagnostics.Length != 0,
                    "An incomplete cleanup records an explicit watchdog failure.");
            }
        }
        else
        {
            Require(ExitCode.HasValue, "The legacy timeout report records an exit code.");
        }
    }

    private static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException(message);
    }
}

internal sealed record YoloVideoTimeoutObservation
{
    public required string AtLocal { get; init; }
    public required double ElapsedSeconds { get; init; }
    public double? CpuSeconds { get; init; }
    public int? Threads { get; init; }
    public string? SamplingDiagnostic { get; init; }

    internal void Validate()
    {
        bool hasCompleteSample = CpuSeconds.HasValue && Threads.HasValue;
        bool hasNoSample = !CpuSeconds.HasValue && !Threads.HasValue;
        if (!DateTimeOffset.TryParse(AtLocal, out _) || ElapsedSeconds <= 0 ||
            hasCompleteSample && (CpuSeconds < 0 || Threads <= 0) ||
            !hasCompleteSample && (!hasNoSample ||
                string.IsNullOrWhiteSpace(SamplingDiagnostic)))
        {
            throw new InvalidOperationException(
                "The last alive process observation is incomplete.");
        }
    }
}

internal sealed record YoloVideoTimeoutProcessEvidence
{
    public required int ProcessId { get; init; }
    public required int ParentProcessId { get; init; }
    public required string ProcessName { get; init; }
    public required string Role { get; init; }
    public required string StartedAtUtc { get; init; }
    public required bool TerminationConfirmed { get; init; }
    public required string? ConfirmedAtUtc { get; init; }
    public required string? VerificationDiagnostic { get; init; }

    internal void Validate()
    {
        if (ProcessId <= 0 || ParentProcessId < 0 || ProcessName.Length == 0 ||
            Role is not ("root" or "descendant") ||
            !DateTimeOffset.TryParse(StartedAtUtc, out _) ||
            TerminationConfirmed && (ConfirmedAtUtc is null ||
                !DateTimeOffset.TryParse(ConfirmedAtUtc, out _)) ||
            !TerminationConfirmed && string.IsNullOrWhiteSpace(VerificationDiagnostic))
        {
            throw new InvalidOperationException(
                "The timeout process identity and termination evidence is incomplete.");
        }
    }
}

internal static class YoloVideoBenchmarkReportTests
{
    internal static void Run()
    {
        Require(Math.Abs(YoloVideoBenchmarkReport.Percentile(
            [1, 2, 3, 4], 50) - 2) < 0.000001, "Nearest-rank P50");
        Require(Math.Abs(YoloVideoBenchmarkReport.Percentile(
            [1, 2, 3, 4], 95) - 4) < 0.000001, "Nearest-rank P95");
        YoloVideoBenchmarkReport valid = CreateValidPairedReport();
        valid.Validate();
        string json = JsonSerializer.Serialize(
            valid, YoloVideoBenchmarkJson.Default.YoloVideoBenchmarkReport);
        Require(json.Length > 0, "AOT-safe report JSON");
        CreateValidPairedReport(realModel: true).Validate();
        ExpectFailure(CreateInvalidPairedReport(report =>
            report.Model.Length = YoloVideoModelEvidence.RealYolov8nLength - 1,
            realModel: true), "paired model length");
        ExpectFailure(CreateInvalidPairedReport(report =>
            report.Model.Sha256 = new string('0', 64),
            realModel: true), "paired model hash");
        ExpectFailure(CreateInvalidPairedReport(report => report.PairedCodecs[0] =
            CopyCodec(report.PairedCodecs[0], PairCount: 59)), "count");
        ExpectFailure(CreateInvalidPairedReport(report => report.PairedCodecs[0] =
            CopyCodec(report.PairedCodecs[0], DirectSampleCount: 59)), "direct count");
        ExpectFailure(CreateInvalidPairedReport(report => report.PairedCodecs[0].Pairs[1] =
            CopyPair(report.PairedCodecs[0].Pairs[1], PairNumber: 0)), "reused pair");
        ExpectFailure(CreateInvalidPairedReport(report => report.PairedCodecs[0].Pairs[0] =
            CopyPair(report.PairedCodecs[0].Pairs[0], ExecutionOrder: "VideoFirst")), "pair order");
        ExpectFailure(CreateInvalidPairedReport(report => report.PairedCodecs[0].PublicProcessingTimingField =
            "DetectDuration"), "public timing");
        ExpectFailure(CreateInvalidPairedReport(report => report.PairedCodecs[0].RuntimeKind =
            "ManagedAot"), "mixed runtime");
        ExpectFailure(CreateInvalidPairedReport(report => report.Source.PackageSha256 = ""),
            "package hash");
        ExpectFailure(CreateInvalidPairedReport(report => report.Source.SourceLockSha256 = ""),
            "source-lock hash");
        ExpectFailure(CreateInvalidPairedReport(report => report.Source.RidPayloadSha256 = ""),
            "RID payload hash");
        ExpectFailure(CreateInvalidPairedReport(report => report.Model.Sha256 = ""),
            "model hash");
        ExpectFailure(CreateInvalidPairedReport(report => report.Fixtures[0].MediaSha256 = ""),
            "fixture media hash");
        ExpectFailure(CreateInvalidPairedReport(report => report.Fixtures[0].ManifestSha256 = ""),
            "fixture manifest hash");
        ExpectFailure(CreateInvalidPairedReport(report => report.PairedCodecs[0].Pairs =
            report.PairedCodecs[0].Pairs.Take(59).ToArray()), "trimmed pairs");
        ExpectFailure(CreateInvalidPairedReport(report => report.PairedCodecs[0].Pairs[1] =
            CopyPair(report.PairedCodecs[0].Pairs[1], VideoFrameNumber: 0)), "looped video frame");
        ExpectFailure(CreateInvalidPairedReport(report => report.PairedCodecs[0].VideoPhases.ConvertTicks = []),
            "phase count");
        ExpectFailure(CreateInvalidPairedReport(report => report.Fixtures =
            [report.Fixtures[0], report.Fixtures[1], report.Fixtures[0]]), "pooled fixtures");
        YoloVideoBenchmarkReport overLimit = CreateValidPairedReport();
        for (int index = 0; index < overLimit.PairedCodecs[0].VideoProcessingTicks.Length; index++)
        {
            overLimit.PairedCodecs[0].VideoProcessingTicks[index] = 121;
            overLimit.PairedCodecs[0].Pairs[index].VideoProcessingTicks = 121;
        }
        overLimit.PairedCodecs[0].OverheadPercent = 21;
        overLimit.PairedCodecs[0].VideoP50Ticks = 121;
        overLimit.PairedCodecs[0].VideoP95Ticks = 121;
        overLimit.PairedCodecs[0].VideoP99Ticks = 121;
        ExpectFailure(overLimit, "overhead");
        overLimit.Passed = false;
        overLimit.PassFailReason = "H264 exceeded the 20% gate.";
        overLimit.Validate(requirePassed: false);
        YoloVideoBenchmarkReport contention = CreateValidContentionReport();
        contention.Validate();
        json = JsonSerializer.Serialize(
            contention, YoloVideoBenchmarkJson.Default.YoloVideoBenchmarkReport);
        Require(json.Length > 0, "AOT-safe contention report JSON");
        ExpectFailure(CreateInvalidContentionReport(report => report.Contention[0] =
            CopyContention(report.Contention[0], StreamCount: 2)), "contention stream count");
        ExpectFailure(CreateInvalidContentionReport(report => report.Contention[0] =
            CopyContention(report.Contention[0], TotalProcessedFrames: 59)), "contention frame count");
        ExpectFailure(CreateInvalidContentionReport(report => report.Contention[0] =
            CopyContention(report.Contention[0], DirectSampleCount: 1)), "contention direct count");
        ExpectFailure(CreateInvalidContentionReport(report =>
            report.Contention[0].VideoPhases.ConvertTicks = []), "contention phase count");
        ExpectFailure(CreateInvalidContentionReport(report => report.Contention =
            report.Contention.Take(2).ToArray()), "contention pooled lanes");
        YoloVideoSoakReport soak = CreateValidSoakReport();
        soak.Validate();
        json = JsonSerializer.Serialize(
            soak, YoloVideoBenchmarkJson.Default.YoloVideoSoakReport);
        Require(json.Contains("\"runtimeKind\": \"ManagedJit\"",
            StringComparison.Ordinal), "AOT-safe soak runtime JSON");
        YoloVideoSoakReport shortSoak = CreateValidSoakReport();
        shortSoak = shortSoak with { DurationSeconds = 599 };
        ExpectSoakFailure(shortSoak, "soak duration");
        ExpectSoakFailure(CreateValidSoakReport() with
        {
            RequestedDurationSeconds = 601,
            DurationSeconds = 601.25,
        }, "soak approved duration");
        (CreateValidSoakReport() with
        {
            RequestedDurationSeconds = 3600,
            DurationSeconds = 3600.25,
        }).Validate();
        ExpectSoakFailure(CreateValidSoakReport() with
        {
            Model = new YoloVideoModelEvidence
            {
                Path = "wrong.onnx",
                Length = YoloVideoModelEvidence.RealYolov8nLength - 1,
                Sha256 = YoloVideoModelEvidence.RealYolov8nSha256,
            },
        }, "soak model length");
        ExpectSoakFailure(CreateValidSoakReport() with
        {
            Model = new YoloVideoModelEvidence
            {
                Path = "wrong.onnx",
                Length = YoloVideoModelEvidence.RealYolov8nLength,
                Sha256 = new string('0', 64),
            },
        }, "soak model hash");
        YoloVideoSoakReport legacySoak = CreateValidSoakReport() with
        {
            Runtime = RuntimeEvidence(includeInstructionSetEvidence: false),
        };
        legacySoak.Validate();
        YoloVideoSoakReport staleSoak = CreateValidSoakReport() with
        {
            StaleDetectFrames = 1,
            Passed = false,
            PassFailReason = "stale frame",
        };
        staleSoak.Validate(requirePassed: false);
        ExpectSoakFailure(staleSoak with { Passed = true }, "soak stale pass flag");
        YoloVideoFirstFrameReport firstFrame = CreateValidFirstFrameReport();
        firstFrame.Validate();
        json = JsonSerializer.Serialize(
            firstFrame, YoloVideoBenchmarkJson.Default.YoloVideoFirstFrameReport);
        Require(json.Contains("\"instructionSet\": \"native\"",
            StringComparison.Ordinal), "AOT-safe first-frame runtime JSON");
        ExpectFirstFrameFailure(CreateValidFirstFrameReport() with
        {
            Runtime = RuntimeEvidence(nativeAot: true,
                includeInstructionSetEvidence: false),
        }, "missing AOT instruction set evidence");
        ExpectFirstFrameFailure(CreateValidFirstFrameReport() with
        {
            Runtime = RuntimeEvidence(nativeAot: true,
                partialInstructionSetEvidence: true),
        }, "partial AOT instruction set evidence");
        ExpectFirstFrameFailure(CreateValidFirstFrameReport() with
        {
            Runtime = RuntimeEvidence(nativeAot: true,
                instructionSetOverride: "avx2"),
        }, "wrong AOT instruction set evidence");
        ExpectFirstFrameFailure(CreateValidFirstFrameReport() with
        {
            Model = new YoloVideoModelEvidence
            {
                Path = "wrong.onnx",
                Length = YoloVideoModelEvidence.RealYolov8nLength - 1,
                Sha256 = YoloVideoModelEvidence.RealYolov8nSha256,
            },
        }, "first-frame model length");
        ExpectFirstFrameFailure(CreateValidFirstFrameReport() with
        {
            Model = new YoloVideoModelEvidence
            {
                Path = "wrong.onnx",
                Length = YoloVideoModelEvidence.RealYolov8nLength,
                Sha256 = new string('0', 64),
            },
        }, "first-frame model hash");
        YoloVideoFirstFrameReport partial = CreateValidFirstFrameReport() with
        {
            SourceOpenTicks = null,
            ConnectedAfterSourceOpenTicks = null,
            FirstDetectionAfterConnectedTicks = null,
            PublicProcessingTicks = null,
            FrameSequenceNumber = null,
            BoxCount = null,
            VideoPhases = null,
            Ownership = null,
            WorkingSet = null,
            LastCompletedPhase = "model-load",
            ActivePhase = "source-open",
            Completed = false,
            Passed = false,
            PassFailReason = "Probe in progress: source open.",
        };
        partial.Validate();
        json = JsonSerializer.Serialize(
            partial, YoloVideoBenchmarkJson.Default.YoloVideoFirstFrameReport);
        Require(json.Contains("\"activePhase\": \"source-open\"",
            StringComparison.Ordinal), "AOT-safe partial first-frame JSON");
        YoloVideoFirstFrameReport slowFirstFrame = CreateValidFirstFrameReport() with
        {
            FirstDetectionAfterConnectedTicks =
                YoloVideoFirstFrameBenchmark.FirstDetectionMaximumTicks,
            Passed = false,
            PassFailReason = "The one-second gate was not met.",
        };
        slowFirstFrame.Validate();
        ExpectFirstFrameFailure(slowFirstFrame with { Passed = true }, "phase threshold");
        YoloVideoTimeoutReport timeout = CreateValidTimeoutReport();
        timeout.Validate();
        json = JsonSerializer.Serialize(
            timeout, YoloVideoBenchmarkJson.Default.YoloVideoTimeoutReport);
        Require(json.Length > 0, "AOT-safe timeout report JSON");
        ExpectTimeoutFailure(timeout with { ModelLength = 1 }, "timeout model length");
        ExpectTimeoutFailure(timeout with { MaximumSeconds = 301 }, "timeout maximum");
        ExpectTimeoutFailure(timeout with { ElapsedSeconds = 299 }, "timeout elapsed");
        ExpectTimeoutFailure(timeout with { Passed = true }, "timeout pass flag");
        ExpectTimeoutFailure(timeout with { ProcessId = 9999 }, "timeout root identity");
        YoloVideoTimeoutReport cleanupFailure = timeout with
        {
            Status = "watchdog-cleanup-failed",
            ExitCode = null,
            ElapsedSeconds = 2,
            LastAliveObservation = new()
            {
                AtLocal = "2026-01-01T00:00:02+00:00",
                ElapsedSeconds = 2,
                CpuSeconds = null,
                Threads = null,
                SamplingDiagnostic = "The live process sample was unavailable.",
            },
            ProcessTree =
            [
                timeout.ProcessTree![0] with
                {
                    TerminationConfirmed = false,
                    ConfirmedAtUtc = null,
                    VerificationDiagnostic = "The root wait failed.",
                },
            ],
            RootWaitCompleted = false,
            CleanupSucceeded = false,
            WatchdogDiagnostics = ["The root wait failed."],
        };
        cleanupFailure.Validate();
        ExpectTimeoutFailure(cleanupFailure with { WatchdogDiagnostics = [] },
            "timeout cleanup diagnostics");
        ValidateCommittedReports();
        Console.WriteLine("PASS paired/contention/soak/first-frame/timeout schema, committed evidence, and failure sentinels.");
    }

    private static YoloVideoBenchmarkReport CreateValidPairedReport(bool realModel = false) =>
        CreateInvalidPairedReport(_ => { }, realModel);

    private static YoloVideoBenchmarkReport CreateValidContentionReport() =>
        CreateInvalidContentionReport(_ => { });

    private static YoloVideoSoakReport CreateValidSoakReport() => new()
    {
        SchemaVersion = YoloVideoSoakReport.CurrentSchemaVersion,
        Mode = "soak",
        EvidenceKind = "real-model-h264-soak",
        RuntimeKind = "ManagedJit",
        TimestampUtc = "2026-01-01T00:00:00Z",
        RequestedDurationSeconds = 600,
        DurationSeconds = 600.25,
        Source = SourceEvidence(),
        Runtime = RuntimeEvidence(),
        Model = RealModelEvidence(),
        Fixtures = [Fixture("H264")],
        ReferencePasses = 1,
        CompletedPasses = 2,
        FreshSourceOpens = 3,
        FreshSessionOpens = 3,
        FramesProcessed = 120,
        FrameResultsCompared = 120,
        NativeHandlesChecked = 15,
        MaximumQueuedFrames = 1,
        MaximumOwnedFrames = 2,
        MaximumOwnedBytes = 32L << 20,
        Ownership = Ownership(),
        StaleDetectFrames = 0,
        TerminalRetries = 0,
        LeakedHandles = 0,
        FalseDeadlineReleases = 0,
        OwnershipCapExcesses = 0,
        WorkingSet = new() { BaselineBytes = 1, PeakBytes = 2, EndBytes = 1 },
        Passed = true,
        PassFailReason = "passed",
    };

    private static YoloVideoFirstFrameReport CreateValidFirstFrameReport() => new()
    {
        SchemaVersion = YoloVideoFirstFrameReport.CurrentSchemaVersion,
        Mode = "real-model-first-frame",
        EvidenceKind = "real-model-h264-first-frame",
        RuntimeKind = "ManagedAot",
        TimestampUtc = "2026-01-01T00:00:00Z",
        MaximumSeconds = 180,
        Source = SourceEvidence(),
        Runtime = RuntimeEvidence(nativeAot: true),
        Model = RealModelEvidence(),
        Fixtures = [Fixture("H264")],
        ModelLoadTicks = 1_000_000,
        SourceOpenTicks = 500_000,
        ConnectedAfterSourceOpenTicks = 250_000,
        FirstDetectionAfterConnectedTicks = 900_000,
        PublicProcessingTicks = 800_000,
        TotalElapsedTicks = 2_650_000,
        DurationSeconds = 0.265,
        FrameSequenceNumber = 1,
        BoxCount = 3,
        VideoPhases = PhaseEvidence(1),
        Ownership = Ownership(),
        WorkingSet = new() { BaselineBytes = 1, PeakBytes = 2, EndBytes = 1 },
        LastCompletedPhase = "first-detection",
        ActivePhase = null,
        Completed = true,
        DeadlineExceeded = false,
        TerminatedByDeadline = false,
        Passed = true,
        PassFailReason = "passed",
    };

    private static YoloVideoTimeoutReport CreateValidTimeoutReport() => new()
    {
        SchemaVersion = YoloVideoTimeoutReport.CurrentSchemaVersion,
        Mode = "real-model-paired-overhead",
        EvidenceKind = "real-model-diagnostic-timeout",
        RuntimeKind = "ManagedAot",
        Passed = false,
        Status = "terminated-by-external-hard-cutoff",
        Command = "benchmark.exe --real-model-paired-overhead",
        ModelPath = "yolov8n.onnx",
        ModelLength = YoloVideoModelEvidence.RealYolov8nLength,
        ModelSha256 = YoloVideoModelEvidence.RealYolov8nSha256,
        ProcessId = 1234,
        StartedAtLocal = "2026-01-01T00:00:00+00:00",
        LastAliveObservation = new()
        {
            AtLocal = "2026-01-01T00:05:00+00:00",
            ElapsedSeconds = 300.1,
            CpuSeconds = 299.9,
            Threads = 5,
        },
        ConfirmedAbsentAtLocal = "2026-01-01T00:05:01+00:00",
        ExitCode = -1,
        LastCompletedCodec = null,
        ReportPath = "artifacts/yolo-video/real-yolov8n-aot-paired.json",
        ReportCreated = false,
        Reason = "The external hard deadline terminated the process tree.",
        TimestampUtc = "2026-01-01T00:05:01Z",
        ElapsedSeconds = 300.1,
        MaximumSeconds = 300,
        ProcessTree =
        [
            new()
            {
                ProcessId = 1234,
                ParentProcessId = 0,
                ProcessName = "Maomi.LLM.Yolo.Video.Benchmarks",
                Role = "root",
                StartedAtUtc = "2026-01-01T00:00:00Z",
                TerminationConfirmed = true,
                ConfirmedAtUtc = "2026-01-01T00:05:01Z",
                VerificationDiagnostic = null,
            },
        ],
        KillAttempted = true,
        KillCompleted = true,
        RootWaitCompleted = true,
        OutputDrainCompleted = true,
        CleanupSucceeded = true,
        WatchdogDiagnostics = [],
    };

    private static YoloVideoBenchmarkReport CreateInvalidPairedReport(
        Action<YoloVideoBenchmarkReport> mutate,
        bool realModel = false)
    {
        var report = new YoloVideoBenchmarkReport
        {
            SchemaVersion = YoloVideoBenchmarkReport.CurrentSchemaVersion,
            Mode = realModel ? "real-model-paired-overhead" : "paired-overhead",
            EvidenceKind = realModel
                ? "diagnostic-direct-video-parity"
                : "frozen-fixture-qualification",
            RuntimeKind = "ManagedJit",
            TimestampUtc = "2026-01-01T00:00:00Z",
            Source = SourceEvidence(),
            Runtime = RuntimeEvidence(),
            Model = realModel ? RealModelEvidence() : ModelEvidence(),
            Fixtures = [Fixture("H264"), Fixture("H265")],
            PairedCodecs = [Codec("H264", "ManagedJit"), Codec("H265", "ManagedJit")],
            Contention = [],
            WorkingSet = new() { BaselineBytes = 1, PeakBytes = 2, EndBytes = 1 },
            Passed = true,
            PassFailReason = "passed",
        };
        mutate(report);
        return report;
    }

    private static YoloVideoBenchmarkReport CreateInvalidContentionReport(
        Action<YoloVideoBenchmarkReport> mutate)
    {
        var report = new YoloVideoBenchmarkReport
        {
            SchemaVersion = YoloVideoBenchmarkReport.CurrentSchemaVersion,
            Mode = "contention",
            EvidenceKind = "frozen-fixture-contention",
            RuntimeKind = "ManagedJit",
            TimestampUtc = "2026-01-01T00:00:00Z",
            Source = SourceEvidence(),
            Runtime = RuntimeEvidence(),
            Model = ModelEvidence(),
            Fixtures = [Fixture("H264")],
            PairedCodecs = [],
            Contention = [Contention(1), Contention(2), Contention(4)],
            WorkingSet = new() { BaselineBytes = 1, PeakBytes = 2, EndBytes = 1 },
            Passed = true,
            PassFailReason = "passed",
        };
        mutate(report);
        return report;
    }

    private static YoloVideoPairedCodecReport Codec(string codec, string runtimeKind)
    {
        long[] direct = Enumerable.Repeat(100L, 60).ToArray();
        long[] video = Enumerable.Repeat(120L, 60).ToArray();
        return new()
        {
            Codec = codec,
            RuntimeKind = runtimeKind,
            PairCount = 60,
            DirectSampleCount = 60,
            PublicProcessingTimingField = "ProcessingDuration",
            Pairs = Enumerable.Range(0, 60).Select(index => new YoloVideoPairSample
            {
                PairNumber = index,
                DirectFrameNumber = index,
                VideoFrameNumber = index,
                ExecutionOrder = index % 2 == 0 ? "DirectFirst" : "VideoFirst",
                DirectDetectTicks = direct[index],
                VideoProcessingTicks = video[index],
            }).ToArray(),
            DirectDetectTicks = direct,
            VideoProcessingTicks = video,
            VideoPhases = PhaseEvidence(60),
            DirectPhases = YoloPhaseEvidence(60),
            Ownership = Ownership(),
            DirectP50Ticks = 100,
            DirectP95Ticks = 100,
            DirectP99Ticks = 100,
            VideoP50Ticks = 120,
            VideoP95Ticks = 120,
            VideoP99Ticks = 120,
            OverheadPercent = 20,
            ElapsedTicks = 10_000,
        };
    }

    private static YoloVideoPairedCodecReport CopyCodec(
        YoloVideoPairedCodecReport source,
        int? PairCount = null,
        int? DirectSampleCount = null) => new()
    {
        Codec = source.Codec,
        RuntimeKind = source.RuntimeKind,
        PairCount = PairCount ?? source.PairCount,
        DirectSampleCount = DirectSampleCount ?? source.DirectSampleCount,
        PublicProcessingTimingField = source.PublicProcessingTimingField,
        Pairs = source.Pairs,
        DirectDetectTicks = source.DirectDetectTicks,
        VideoProcessingTicks = source.VideoProcessingTicks,
        VideoPhases = source.VideoPhases,
        DirectPhases = source.DirectPhases,
        Ownership = source.Ownership,
        DirectP50Ticks = source.DirectP50Ticks,
        DirectP95Ticks = source.DirectP95Ticks,
        DirectP99Ticks = source.DirectP99Ticks,
        VideoP50Ticks = source.VideoP50Ticks,
        VideoP95Ticks = source.VideoP95Ticks,
        VideoP99Ticks = source.VideoP99Ticks,
        OverheadPercent = source.OverheadPercent,
        ElapsedTicks = source.ElapsedTicks,
    };

    private static YoloVideoPairSample CopyPair(
        YoloVideoPairSample source,
        int? PairNumber = null,
        int? VideoFrameNumber = null,
        string? ExecutionOrder = null) => new()
    {
        PairNumber = PairNumber ?? source.PairNumber,
        DirectFrameNumber = source.DirectFrameNumber,
        VideoFrameNumber = VideoFrameNumber ?? source.VideoFrameNumber,
        ExecutionOrder = ExecutionOrder ?? source.ExecutionOrder,
        DirectDetectTicks = source.DirectDetectTicks,
        VideoProcessingTicks = source.VideoProcessingTicks,
    };

    private static YoloVideoContentionReport Contention(int streamCount)
    {
        int frames = checked(streamCount * 60);
        return new()
        {
            Codec = "H264",
            RuntimeKind = "ManagedJit",
            StreamCount = streamCount,
            FramesPerStream = 60,
            TotalProcessedFrames = frames,
            DirectSampleCount = 0,
            ElapsedTicks = 10_000_000,
            ThroughputFramesPerSecond = frames,
            VideoPhases = PhaseEvidence(frames),
            Ownership = Ownership(),
        };
    }

    private static YoloVideoContentionReport CopyContention(
        YoloVideoContentionReport source,
        int? StreamCount = null,
        int? TotalProcessedFrames = null,
        int? DirectSampleCount = null) => new()
    {
        Codec = source.Codec,
        RuntimeKind = source.RuntimeKind,
        StreamCount = StreamCount ?? source.StreamCount,
        FramesPerStream = source.FramesPerStream,
        TotalProcessedFrames = TotalProcessedFrames ?? source.TotalProcessedFrames,
        DirectSampleCount = DirectSampleCount ?? source.DirectSampleCount,
        ElapsedTicks = source.ElapsedTicks,
        ThroughputFramesPerSecond = source.ThroughputFramesPerSecond,
        VideoPhases = source.VideoPhases,
        Ownership = source.Ownership,
    };

    private static YoloVideoSourceEvidence SourceEvidence() => new()
    {
        SourceLockPath = "source.lock.json",
        SourceLockLength = 1,
        SourceLockSha256 = new string('1', 64),
        VendorManifestPath = "manifest.json",
        VendorManifestLength = 1,
        VendorManifestSha256 = new string('2', 64),
        PackageId = "Maomi.LLM.Runtime.Vision.Video.FFmpeg",
        PackageVersion = "0.1.5",
        PackagePath = "package.nupkg",
        PackageLength = 1,
        PackageSha256 = new string('3', 64),
        RidPayloadLength = 1,
        RidPayloadSha256 = new string('4', 64),
    };

    private static YoloVideoModelEvidence ModelEvidence() => new()
    {
        Path = "tiny.onnx",
        Length = 433,
        Sha256 = new string('7', 64),
    };

    private static YoloVideoModelEvidence RealModelEvidence() => new()
    {
        Path = "yolov8n.onnx",
        Length = YoloVideoModelEvidence.RealYolov8nLength,
        Sha256 = YoloVideoModelEvidence.RealYolov8nSha256,
    };

    private static YoloVideoRuntimeEvidence RuntimeEvidence(
        bool nativeAot = false,
        bool includeInstructionSetEvidence = true,
        bool partialInstructionSetEvidence = false,
        string? instructionSetOverride = null) => new()
    {
        Framework = "test",
        OperatingSystem = "test",
        Architecture = "X64",
        Rid = "win-x64",
        SdkVersion = "test",
        IlcVersion = nativeAot ? "11.0.0" : "not-applicable-managed-jit",
        InstructionSet = partialInstructionSetEvidence
            ? "native"
            : includeInstructionSetEvidence
                ? instructionSetOverride ??
                    (nativeAot ? "native" : "not-applicable-managed-jit")
                : null,
        Avx2Supported = includeInstructionSetEvidence && !partialInstructionSetEvidence
            ? nativeAot
            : null,
        FmaSupported = includeInstructionSetEvidence && !partialInstructionSetEvidence
            ? nativeAot
            : null,
        VectorFloatCount = includeInstructionSetEvidence && !partialInstructionSetEvidence
            ? nativeAot ? 8 : 4
            : null,
        Cpu = "test",
        LogicalProcessors = 1,
        DynamicCodeSupported = !nativeAot,
        ServerGc = false,
        GcConfiguration = "test",
    };

    private static YoloVideoFixtureEvidence Fixture(string codec) => new()
    {
        Codec = codec,
        MediaPath = codec + ".media",
        MediaLength = 1,
        MediaSha256 = new string('5', 64),
        ManifestLength = 1,
        ManifestSha256 = new string('6', 64),
        FrameCount = 60,
    };

    private static YoloVideoPhaseEvidence PhaseEvidence(int count) => new()
    {
        DemuxDecodeTicks = new long[count],
        ConvertTicks = new long[count],
        QueueWaitAndAgeTicks = new long[count],
        BorrowedAndPreprocessTicks = new long[count],
        InferenceTicks = new long[count],
        PostprocessTicks = new long[count],
    };

    private static YoloVideoYoloPhaseEvidence YoloPhaseEvidence(int count) => new()
    {
        PreprocessTicks = new long[count],
        InferenceTicks = new long[count],
        PostprocessTicks = new long[count],
    };

    private static YoloVideoOwnershipEvidence Ownership() => new()
    {
        PeakOwnedFrames = 1,
        PeakOwnedBytes = 1,
        CurrentOwnedFrames = 0,
        CurrentOwnedBytes = 0,
    };

    private static void ValidateCommittedReports()
    {
        string evidenceRoot = Path.Combine(AppContext.BaseDirectory, "evidence", "reports");
        YoloVideoSoakReport soak = JsonSerializer.Deserialize(
            File.ReadAllText(Path.Combine(evidenceRoot, "soak-10m.json")),
            YoloVideoBenchmarkJson.Default.YoloVideoSoakReport) ??
            throw new InvalidOperationException("The committed soak report did not deserialize.");
        soak.Validate();
        Require(soak.Runtime.InstructionSet is null &&
            soak.Runtime.Avx2Supported is null && soak.Runtime.FmaSupported is null &&
            soak.Runtime.VectorFloatCount is null,
            "committed legacy soak runtime evidence remains absent");

        YoloVideoFirstFrameReport firstFrame = JsonSerializer.Deserialize(
            File.ReadAllText(Path.Combine(
                evidenceRoot, "real-yolov8n-aot-first-frame.json")),
            YoloVideoBenchmarkJson.Default.YoloVideoFirstFrameReport) ??
            throw new InvalidOperationException(
                "The committed AOT first-frame report did not deserialize.");
        firstFrame.Validate();

        YoloVideoBenchmarkReport paired = JsonSerializer.Deserialize(
            File.ReadAllText(Path.Combine(evidenceRoot, "real-yolov8n-aot-paired.json")),
            YoloVideoBenchmarkJson.Default.YoloVideoBenchmarkReport) ??
            throw new InvalidOperationException(
                "The committed AOT paired report did not deserialize.");
        paired.Validate();

        YoloVideoTimeoutReport timeout = JsonSerializer.Deserialize(
            File.ReadAllText(Path.Combine(evidenceRoot, "real-yolov8n-aot-timeout.json")),
            YoloVideoBenchmarkJson.Default.YoloVideoTimeoutReport) ??
            throw new InvalidOperationException(
                "The committed AOT timeout report did not deserialize.");
        timeout.Validate();
    }

    private static void ExpectFailure(YoloVideoBenchmarkReport report, string sentinel)
    {
        try
        {
            report.Validate();
        }
        catch (InvalidOperationException)
        {
            return;
        }
        throw new InvalidOperationException("The report accepted failure sentinel: " + sentinel);
    }

    private static void ExpectSoakFailure(YoloVideoSoakReport report, string sentinel)
    {
        try
        {
            report.Validate();
        }
        catch (InvalidOperationException)
        {
            return;
        }
        throw new InvalidOperationException("The soak report accepted failure sentinel: " + sentinel);
    }

    private static void ExpectFirstFrameFailure(
        YoloVideoFirstFrameReport report,
        string sentinel)
    {
        try
        {
            report.Validate();
        }
        catch (InvalidOperationException)
        {
            return;
        }
        throw new InvalidOperationException(
            "The first-frame report accepted failure sentinel: " + sentinel);
    }

    private static void ExpectTimeoutFailure(
        YoloVideoTimeoutReport report,
        string sentinel)
    {
        try
        {
            report.Validate();
        }
        catch (InvalidOperationException)
        {
            return;
        }
        throw new InvalidOperationException(
            "The timeout report accepted failure sentinel: " + sentinel);
    }

    private static void Require(bool condition, string description)
    {
        if (!condition)
            throw new InvalidOperationException("Self-test failed: " + description);
    }
}

[JsonSerializable(typeof(YoloVideoBenchmarkReport))]
[JsonSerializable(typeof(YoloVideoSoakReport))]
[JsonSerializable(typeof(YoloVideoFirstFrameReport))]
[JsonSerializable(typeof(YoloVideoTimeoutReport))]
[JsonSourceGenerationOptions(WriteIndented = true,
    PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow)]
internal partial class YoloVideoBenchmarkJson : JsonSerializerContext;
