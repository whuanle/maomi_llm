using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static class FfmpegFailureMappingTests
{
    internal static async Task RunAsync(
        FfmpegFixtureSet fixtures,
        CancellationToken cancellationToken)
    {
        foreach (string name in new[] { "malformed", "unsupported", "truncation" })
        {
            FfmpegFixtureManifest manifest = fixtures.Manifests.Single(item => item.Name == name);
            FfmpegVideoException expected = await ExpectFfmpegAsync(
                () => ReadFailureAsync(manifest, cancellationToken),
                name + " native failure");
            CheckError(expected, manifest.Failure!, name);
        }

        FfmpegFixtureManifest valid = fixtures.Primary("h264-1080p");
        await using FfmpegVideoSource source = await FfmpegVideoSource.OpenFileAsync(
            valid.MediaPath, FfmpegFileDecodeTests.ToOptions(valid.Options),
            cancellationToken);
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        OperationCanceledException cancellation = await ExpectAsync<OperationCanceledException>(
            async () => await source.ReadAsync(cancelled.Token), "Pre-cancelled file read.");
        FfmpegFixtureManifestTests.Check(cancellation.CancellationToken == cancelled.Token,
            "Cancellation retains the exact token.");

        FfmpegPts pts = new();
        FfmpegFixtureManifestTests.Check(pts.Convert(FfmpegPts.NoTimestamp, 1, 30) is null,
            "AV_NOPTS_VALUE produces no video timestamp.");
        FfmpegFixtureManifestTests.Check(
            pts.Convert(FfmpegPts.AlternateNoTimestamp, 1, 30) is null,
            "Alternate historical NOPTS sentinel produces no video timestamp.");
        using var pool = new FfmpegFramePool();
        using var outstanding = FfmpegExactMemoryOwner.Rent(9, pool);
        outstanding.Memory.Span.Fill(17);
        using (var other = FfmpegExactMemoryOwner.Rent(9, pool))
            other.Memory.Span.Fill(19);
        pool.Dispose();
        FfmpegFixtureManifestTests.Check(outstanding.Memory.Span[0] == 17 &&
            outstanding.Memory.Length == 9, "Outstanding owners survive decoder disposal.");
        outstanding.Dispose();
        FfmpegPtsResult first = pts.Convert(0, 1, 30)!;
        FfmpegPtsResult duplicate = pts.Convert(0, 1, 30)!;
        FfmpegFixtureManifestTests.Check(first.EpochValue == 0 && duplicate.EpochValue == 0,
            "Frozen timestamp setup is exact.");
        FfmpegVideoException timestamp = await ExpectFfmpegAsync(() =>
            Task.FromException(FormatTimestampFailure(pts)), "Backward timestamp failure.");
        CheckException(timestamp, 0, YoloVideoSourceError.FormatError, false);
        FfmpegPts changedTimeBase = new();
        _ = changedTimeBase.Convert(0, 1, 30);
        FfmpegVideoException timeBase = Expect<FfmpegVideoException>(
            () => changedTimeBase.Convert(1, 1001, 30000),
            "Time-base change is a structural timestamp failure.");
        CheckException(timeBase, 0, YoloVideoSourceError.FormatError, false);

        FfmpegFixtureManifestTests.Check(FfmpegPts.Unwrap(0, 0) == 0 &&
            FfmpegPts.Unwrap(5, 10) == 5,
            "Offline 64-bit unwrap uses checked origin arithmetic.");
        Expect<FfmpegVideoException>(() => FfmpegGeometry.Create(
            new(320, 240, 1, 1), new FfmpegVideoOptions { MaximumWidth = 0 }),
            "Impossible geometry is rejected before ownership.");
        Expect<ArgumentOutOfRangeException>(() =>
            FfmpegExactMemoryOwner.Rent(-1), "Impossible owner size.");
        using FfmpegExactMemoryOwner owner = FfmpegExactMemoryOwner.Rent(7);
        FfmpegFixtureManifestTests.Check(owner.Memory.Length == 7,
            "Pooled owner exposes the exact visible byte count.");

        VerifyRotationDirections();
        await VerifyConcurrentReadRejectionAsync(valid, cancellationToken);
    }

    private static void VerifyRotationDirections()
    {
        byte[] source =
        [
            1, 11, 21,
            2, 12, 22,
            3, 13, 23,
            4, 14, 24,
            5, 15, 25,
            6, 16, 26,
        ];
        var quarterTurn = new byte[source.Length];
        FfmpegFrameConverter.Rotate(source, quarterTurn, 3, 2, 2, 3, 90);
        CheckPixelOrder(quarterTurn, [3, 6, 2, 5, 1, 4],
            "90-degree metadata rotates counterclockwise.");

        var threeQuarterTurns = new byte[source.Length];
        FfmpegFrameConverter.Rotate(source, threeQuarterTurns, 3, 2, 2, 3, 270);
        CheckPixelOrder(threeQuarterTurns, [4, 1, 5, 2, 6, 3],
            "270-degree metadata rotates clockwise.");
    }

    private static void CheckPixelOrder(
        ReadOnlySpan<byte> pixels,
        ReadOnlySpan<int> expected,
        string description)
    {
        for (int index = 0; index < expected.Length; index++)
        {
            int value = expected[index];
            FfmpegFixtureManifestTests.Check(
                pixels[index * 3] == value &&
                pixels[index * 3 + 1] == value + 10 &&
                pixels[index * 3 + 2] == value + 20,
                description);
        }
    }

    private static async Task VerifyConcurrentReadRejectionAsync(
        FfmpegFixtureManifest valid,
        CancellationToken cancellationToken)
    {
        await using FfmpegVideoSource concurrent =
            await FfmpegVideoSource.OpenFileAsync(
                valid.MediaPath,
                FfmpegFileDecodeTests.ToOptions(valid.Options),
                cancellationToken);
        concurrent.BeginRead(CancellationToken.None);
        try
        {
            InvalidOperationException error = Expect<InvalidOperationException>(
                () => concurrent.ReadAsync(),
                "A second concurrent FFmpeg read is rejected.");
            FfmpegFixtureManifestTests.Check(error.Message ==
                "Only one FFmpeg video read may be active at a time.",
                "Concurrent-read error is stable.");
        }
        finally
        {
            concurrent.CompleteRead();
        }
    }

    private static async Task ReadFailureAsync(
        FfmpegFixtureManifest manifest,
        CancellationToken cancellationToken)
    {
        await using FfmpegVideoSource source = await FfmpegVideoSource.OpenFileAsync(
            manifest.MediaPath,
            FfmpegFileDecodeTests.ToOptions(manifest.Options),
            cancellationToken);
        while (true)
        {
            YoloVideoReadResult result = await source.ReadAsync(cancellationToken);
            if (result.Kind == YoloVideoReadKind.EndOfStream)
                return;
            result.Frame?.Dispose();
        }
    }

    private static Exception FormatTimestampFailure(FfmpegPts pts)
    {
        try
        {
            _ = pts.Convert(-1, 1, 30);
        }
        catch (Exception error)
        {
            return error;
        }
        return new InvalidOperationException("Backward PTS was not rejected.");
    }

    private static void CheckError(
        FfmpegVideoException error,
        FfmpegExpectedFailure expected,
        string name)
    {
        YoloVideoSourceError enumError = Enum.Parse<YoloVideoSourceError>(expected.Error);
        CheckException(error, expected.NativeStatus, enumError, expected.IsRetryable);
        FfmpegFixtureManifestTests.Check(error.Message ==
            $"FFmpeg video source error: {enumError}; nativeStatus={expected.NativeStatus}; retryable={expected.IsRetryable}.",
            name + " stable redacted exception message.");
    }

    private static void CheckException(
        FfmpegVideoException error,
        int nativeStatus,
        YoloVideoSourceError kind,
        bool isRetryable)
    {
        FfmpegFixtureManifestTests.Check(error.NativeStatus == nativeStatus &&
            error.Error == kind && error.IsRetryable == isRetryable &&
            error.InnerException is null && error.Data.Count == 0,
            "Exact redacted FFmpeg exception fields.");
    }

    private static async Task<FfmpegVideoException> ExpectFfmpegAsync(
        Func<Task> action,
        string description)
    {
        try
        {
            await action();
        }
        catch (FfmpegVideoException error)
        {
            return error;
        }
        catch (Exception error)
        {
            throw new InvalidOperationException(
                description + ": expected FfmpegVideoException, got " + error.GetType().Name,
                error);
        }
        throw new InvalidOperationException(description + ": no exception.");
    }

    private static async Task<T> ExpectAsync<T>(Func<Task> action, string description)
        where T : Exception
    {
        try
        {
            await action();
        }
        catch (Exception error)
        {
            if (error is not T exact)
                throw new InvalidOperationException(
                    description + ": unexpected " + error.GetType().Name, error);
            return exact;
        }
        throw new InvalidOperationException(description + ": no exception.");
    }

    private static TException Expect<TException>(
        Action action,
        string description)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (Exception error)
        {
            if (error is not TException exact)
                throw new InvalidOperationException(
                    description + ": unexpected " + error.GetType().Name, error);
            return exact;
        }
        throw new InvalidOperationException(description + ": no exception.");
    }
}
