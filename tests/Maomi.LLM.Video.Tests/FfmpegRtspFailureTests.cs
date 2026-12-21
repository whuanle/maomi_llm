using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

internal static class FfmpegRtspFailureTests
{
    internal static async Task RunAsync(
        FfmpegFixtureSet fixtures,
        CancellationToken cancellationToken)
    {
        VerifyPolicyAndClock();
        VerifyErrorClassification();
        await VerifyLiteralUrlsAsync();
        await VerifyInitialFailureAsync(fixtures, cancellationToken);
        await VerifyReadTimeoutReconnectAsync(fixtures, cancellationToken);
        await VerifyOpenTimeoutReconnectAsync(fixtures, cancellationToken);
        await VerifyReconnectExhaustionAsync(fixtures, cancellationToken);
        Console.WriteLine("PASS FFmpeg RTSP failure classification and retry policy.");
    }

    private static void VerifyPolicyAndClock()
    {
        var attempts = new List<(int Minimum, int Maximum)>();
        var policy = new FfmpegRtspReconnectPolicy(
            250,
            1_000,
            applyJitter: false,
            (minimum, maximum) =>
            {
                attempts.Add((minimum, maximum));
                return maximum;
            });
        Check(policy.GetDelay(1) == TimeSpan.FromMilliseconds(250) &&
            policy.GetDelay(2) == TimeSpan.FromMilliseconds(500) &&
            policy.GetDelay(3) == TimeSpan.FromMilliseconds(1_000) &&
            policy.GetDelay(4) == TimeSpan.FromMilliseconds(1_000),
            "Reconnect backoff uses exact exponential cap.");
        Check(attempts.Count == 0, "Disabled reconnect jitter is not invoked.");

        var jitter = new FfmpegRtspReconnectPolicy(
            251, 251, applyJitter: true,
            (minimum, maximum) =>
            {
                attempts.Add((minimum, maximum));
                return minimum;
            });
        Check(jitter.GetDelay(1) == TimeSpan.FromMilliseconds(125) &&
            attempts[^1] == (125, 251),
            "Reconnect jitter includes the deterministic lower endpoint.");

        var zero = new FfmpegRtspReconnectPolicy(0, 5000, false);
        Check(zero.GetDelay(1) == TimeSpan.Zero &&
            zero.GetDelay(100) == TimeSpan.Zero,
            "Zero reconnect delay remains accepted and exact.");
        Expect<ArgumentOutOfRangeException>(
            () => new FfmpegRtspReconnectPolicy(-1, 0, false),
            "Negative reconnect delay.");

        var clock = new FfmpegRtspClock();
        FfmpegPtsResult first = clock.Convert(uint.MaxValue - 2, 1, 90_000)!;
        FfmpegPtsResult wrapped = clock.Convert(2, 1, 90_000)!;
        Check(first.RawValue == uint.MaxValue - 2 && first.EpochValue == 0 &&
            wrapped.RawValue == 2 && wrapped.EpochValue == 5,
            "RTSP clock unwraps the 32-bit modular delta within one epoch.");
        var synthetic = new FfmpegRtspClock();
        FfmpegPtsResult syntheticFirst = synthetic.ConvertOrSynthesize(
            FfmpegPts.NoTimestamp, 1, 90_000, 30, 1)!;
        FfmpegPtsResult syntheticSecond = synthetic.ConvertOrSynthesize(
            FfmpegPts.NoTimestamp, 1, 90_000, 30, 1)!;
        Check(syntheticFirst.RawValue == 0 && syntheticFirst.EpochValue == 0 &&
            syntheticSecond.RawValue == 3000 && syntheticSecond.EpochValue == 3000,
            "RTSP clock synthesizes a deterministic 90 kHz timeline when FFmpeg omits PTS.");
        ExpectFfmpeg(
            () => clock.Convert(1, 1, 90_000),
            YoloVideoSourceError.FormatError,
            0,
            "Backward modular RTP timestamp.");
        ExpectFfmpeg(
            () => new FfmpegRtspClock().Convert((long)uint.MaxValue + 1, 1, 90_000),
            YoloVideoSourceError.FormatError,
            0,
            "RTP timestamp wider than 32 bits.");
    }

    private static void VerifyErrorClassification()
    {
        CheckError(FfmpegErrors.Demux(-5), YoloVideoSourceError.IoError, -5);
        CheckError(FfmpegErrors.Demux(-13), YoloVideoSourceError.AuthenticationError, -13);
        CheckError(FfmpegErrors.Demux(-825242872),
            YoloVideoSourceError.AuthenticationError, -825242872);
        CheckError(FfmpegErrors.Demux(-858797304),
            YoloVideoSourceError.AuthenticationError, -858797304);
        CheckError(FfmpegErrors.Demux(-12), YoloVideoSourceError.LimitExceeded, -12);
        CheckError(FfmpegErrors.Demux(-1094995529), YoloVideoSourceError.FormatError,
            -1094995529);
        CheckError(FfmpegErrors.Demux(-1414484560), YoloVideoSourceError.Unsupported,
            -1414484560);
        CheckError(FfmpegErrors.Demux(-1234567), YoloVideoSourceError.InternalError,
            -1234567);

        foreach (FfmpegVideoException terminal in new[]
        {
            FfmpegErrors.Demux(-13),
            FfmpegErrors.Demux(-12),
            FfmpegErrors.Demux(-1094995529),
            FfmpegErrors.Demux(-1414484560),
            FfmpegErrors.Demux(-1234567),
            new FfmpegVideoException(0, YoloVideoSourceError.DecodeError, false),
        })
        {
            Check(!FfmpegErrors.TryGetRtspReconnectReason(
                    terminal, opening: false, out _),
                "Terminal RTSP failure is never classified as retryable.");
        }

        Check(FfmpegErrors.TryGetRtspReconnectReason(
            FfmpegErrors.Demux(-5), opening: false,
            out YoloVideoReconnectReason network) &&
            network == YoloVideoReconnectReason.NetworkIo,
            "Post-open network failure is reconnectable.");
        Check(FfmpegErrors.TryGetRtspReconnectReason(
            new FfmpegVideoException(-1414092869, YoloVideoSourceError.Timeout, true),
            opening: false, out YoloVideoReconnectReason readTimeout) &&
            readTimeout == YoloVideoReconnectReason.ReadTimeout,
            "Read timeout is reconnectable after open.");
        Check(FfmpegErrors.TryGetRtspReconnectReason(
            new FfmpegVideoException(-1414092869, YoloVideoSourceError.Timeout, true),
            opening: true, out YoloVideoReconnectReason openTimeout) &&
            openTimeout == YoloVideoReconnectReason.OpenTimeout,
            "Open timeout is reconnectable after the initial connection.");
    }

    private static async Task VerifyLiteralUrlsAsync()
    {
        foreach (Uri uri in new[]
        {
            new Uri("stream", UriKind.Relative),
            new Uri("RTSP://127.0.0.1/video"),
            new Uri("http://127.0.0.1/video"),
            new Uri("rtsp://127.0.0.1/video#fragment"),
        })
        {
            FfmpegVideoException error = await ExpectFfmpegAsync(
                () => FfmpegVideoSource.ConnectRtspAsync(uri).AsTask(),
                "Literal RTSP URI validation.");
            CheckError(error, YoloVideoSourceError.InvalidArgument, 0);
        }
    }

    private static async Task VerifyInitialFailureAsync(
        FfmpegFixtureSet fixtures,
        CancellationToken cancellationToken)
    {
        await using ScriptedRtspServer server = ScriptedRtspServer.Start(
            FfmpegRtspTests.LoadFixture(fixtures),
            ScriptedRtspServerMode.InitialAuthenticationFailure);
        FfmpegVideoException error = await ExpectFfmpegAsync(
            () => FfmpegVideoSource.ConnectRtspAsync(
                server.Uri, RtspOptions(), cancellationToken).AsTask(),
            "Initial RTSP authentication failure is terminal.");
        Check(error.Error == YoloVideoSourceError.AuthenticationError &&
            !error.IsRetryable,
            $"Initial RTSP authentication failure is classified as terminal; " +
            $"actual error={error.Error}, status={error.NativeStatus}, " +
            $"retryable={error.IsRetryable}.");
        Check(server.AcceptedConnections == 1,
            "Initial RTSP authentication failure does not reconnect.");
        Check(!error.Message.Contains(server.Uri.OriginalString, StringComparison.Ordinal),
            "Initial RTSP authentication failure is redacted.");
    }

    private static async Task VerifyReadTimeoutReconnectAsync(
        FfmpegFixtureSet fixtures,
        CancellationToken cancellationToken)
    {
        await using ScriptedRtspServer server = ScriptedRtspServer.Start(
            FfmpegRtspTests.LoadFixture(fixtures),
            ScriptedRtspServerMode.HoldAfterFirstSegment);
        FfmpegRtspOptions options = RtspOptions() with
        {
            Decoder = new FfmpegVideoOptions { ReadTimeout = TimeSpan.FromMilliseconds(75) },
        };
        await using FfmpegVideoSource source = await FfmpegVideoSource.ConnectRtspAsync(
            server.Uri, options, cancellationToken);
        Check((await source.ReadAsync(cancellationToken)).Kind ==
            YoloVideoReadKind.Connected, "Read-timeout source emits Connected first.");
        YoloVideoReadResult result = await ReadUntilTransitionAsync(
            source, 40, cancellationToken);
        Check(result.Transition is YoloVideoSourceTransition transition &&
            transition.Kind == YoloVideoReadKind.Reconnecting &&
            transition.ConnectionEpoch == 0 && transition.Attempt == 1 &&
            transition.Reason == YoloVideoReconnectReason.ReadTimeout &&
            transition.RetryDelay == TimeSpan.Zero,
            "Post-open blocked read publishes a zero-delay ReadTimeout reconnect.");
    }

    private static async Task VerifyOpenTimeoutReconnectAsync(
        FfmpegFixtureSet fixtures,
        CancellationToken cancellationToken)
    {
        await using ScriptedRtspServer server = ScriptedRtspServer.Start(
            FfmpegRtspTests.LoadFixture(fixtures),
            ScriptedRtspServerMode.ReconnectOpenTimeout);
        FfmpegRtspOptions options = RtspOptions() with
        {
            Decoder = new FfmpegVideoOptions
            {
                OpenTimeout = TimeSpan.FromMilliseconds(75),
                ReadTimeout = TimeSpan.FromSeconds(5),
            },
            MaximumReconnectAttempts = 2,
        };
        await using FfmpegVideoSource source = await FfmpegVideoSource.ConnectRtspAsync(
            server.Uri, options, cancellationToken);
        await source.ReadAsync(cancellationToken);
        YoloVideoReadResult eof = await ReadUntilTransitionAsync(
            source, 40, cancellationToken);
        Check(eof.Transition?.Reason == YoloVideoReconnectReason.EndOfStream,
            "First RTSP TCP close starts reconnect.");
        YoloVideoReadResult timeout = await source.ReadAsync(cancellationToken);
        Check(timeout.Transition is YoloVideoSourceTransition transition &&
            transition.Kind == YoloVideoReadKind.Reconnecting &&
            transition.ConnectionEpoch == 0 && transition.Attempt == 2 &&
            transition.Reason == YoloVideoReconnectReason.OpenTimeout,
            "Reconnect open timeout publishes the next attempt on the old epoch.");
    }

    private static async Task VerifyReconnectExhaustionAsync(
        FfmpegFixtureSet fixtures,
        CancellationToken cancellationToken)
    {
        await using ScriptedRtspServer server = ScriptedRtspServer.Start(
            FfmpegRtspTests.LoadFixture(fixtures),
            ScriptedRtspServerMode.ReconnectOpenTimeout);
        FfmpegRtspOptions options = RtspOptions() with
        {
            Decoder = new FfmpegVideoOptions
            {
                OpenTimeout = TimeSpan.FromMilliseconds(75),
                ReadTimeout = TimeSpan.FromSeconds(5),
            },
            MaximumReconnectAttempts = 1,
        };
        await using FfmpegVideoSource source = await FfmpegVideoSource.ConnectRtspAsync(
            server.Uri, options, cancellationToken);
        await source.ReadAsync(cancellationToken);
        await ReadUntilTransitionAsync(source, 40, cancellationToken);
        FfmpegVideoException error = await ExpectFfmpegAsync(
            () => source.ReadAsync(cancellationToken).AsTask(),
            "RTSP reconnect exhaustion.");
        Check(error.Error == YoloVideoSourceError.ReconnectAttemptsExceeded &&
            !error.IsRetryable && error.NativeStatus != 0 &&
            error.InnerException is null && error.Data.Count == 0,
            "Reconnect exhaustion retains the final native timeout status.");
    }

    private static async Task<YoloVideoReadResult> ReadUntilTransitionAsync(
        FfmpegVideoSource source,
        int maximumFrames,
        CancellationToken cancellationToken)
    {
        for (int index = 0; index < maximumFrames; index++)
        {
            YoloVideoReadResult result = await source.ReadAsync(cancellationToken);
            if (result.Transition is not null)
                return result;
            result.Frame?.Dispose();
        }
        throw new InvalidOperationException("Expected RTSP transition was not observed.");
    }

    private static FfmpegRtspOptions RtspOptions() => new()
    {
        Decoder = new FfmpegVideoOptions
        {
            OpenTimeout = TimeSpan.FromSeconds(2),
            ReadTimeout = TimeSpan.FromSeconds(2),
        },
        InitialReconnectDelay = TimeSpan.Zero,
        MaximumReconnectDelay = TimeSpan.Zero,
        MaximumReconnectAttempts = 2,
        ApplyJitter = false,
    };

    private static void CheckError(
        FfmpegVideoException error,
        YoloVideoSourceError expected,
        int nativeStatus)
    {
        Check(error.Error == expected && error.NativeStatus == nativeStatus &&
            !error.IsRetryable && error.InnerException is null && error.Data.Count == 0,
            "FFmpeg failure classification is exact and redacted.");
    }

    private static void ExpectFfmpeg(
        Action action,
        YoloVideoSourceError expected,
        int nativeStatus,
        string description)
    {
        try
        {
            action();
        }
        catch (FfmpegVideoException error)
        {
            CheckError(error, expected, nativeStatus);
            return;
        }
        throw new InvalidOperationException(description + ": no FFmpeg exception.");
    }

    private static async Task<FfmpegVideoException> ExpectFfmpegAsync(
        Func<Task> action,
        string description)
    {
        try
        {
            await action().ConfigureAwait(false);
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

    private static void Expect<TException>(Action action, string description)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }
        catch (Exception error)
        {
            throw new InvalidOperationException(
                description + ": unexpected " + error.GetType().Name, error);
        }
        throw new InvalidOperationException(description + ": no exception.");
    }

    private static void Check(bool condition, string message) =>
        FfmpegFixtureManifestTests.Check(condition, message);
}
