using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static class FfmpegOptionTests
{
    public static void Run()
    {
        var video = new FfmpegVideoOptions();
        Check(video.MaximumWidth == 1920 && video.MaximumHeight == 1080 &&
            video.MaximumFrameBytes == 16L << 20 && video.DecoderThreads == 1 &&
            video.OpenTimeout == TimeSpan.FromSeconds(10) &&
            video.ReadTimeout == TimeSpan.FromSeconds(5) &&
            video.MaximumProbeBytes == 5_000_000 &&
            video.MaximumAnalyzeDuration == TimeSpan.FromSeconds(5),
            "Default decoder options are frozen.");

        var rtsp = new FfmpegRtspOptions();
        Check(rtsp.Decoder is not null &&
            rtsp.InitialReconnectDelay == TimeSpan.FromMilliseconds(250) &&
            rtsp.MaximumReconnectDelay == TimeSpan.FromSeconds(5) &&
            rtsp.MaximumReconnectAttempts == 8 && rtsp.ApplyJitter,
            "Default RTSP options are frozen.");

        ValidVideoBounds();
        InvalidVideoBounds();
        InvalidTimeSpans();
        ValidRtspBounds();
        InvalidRtspBounds();
        InvalidLoaderOptions();
        Check(FfmpegNativeLibrary.LoadedPaths.Count == 0,
            "Option validation never initializes native modules.");
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 0 &&
            !FfmpegNativeLibrary.IsNetworkInitialized &&
            FfmpegNativeLibrary.NetworkInitializationCount == 0 &&
            FfmpegNativeLibrary.NetworkDeinitializationCount == 0,
            "Option validation never acquires native lifetime state.");

        var error = new FfmpegVideoException(
            -17, YoloVideoSourceError.DecodeError, isRetryable: true);
        Check(error.NativeStatus == -17 &&
            error.Error == YoloVideoSourceError.DecodeError && error.IsRetryable &&
            error.Message ==
                "FFmpeg video source error: DecodeError; nativeStatus=-17; retryable=True.",
            "FFmpeg exceptions expose only stable typed diagnostics.");

        Console.WriteLine("PASS FFmpeg option contracts.");
    }

    private static void ValidVideoBounds()
    {
        new FfmpegVideoOptions
        {
            MaximumWidth = 1,
            MaximumHeight = 1,
            MaximumFrameBytes = 3,
            DecoderThreads = 1,
            OpenTimeout = TimeSpan.FromMilliseconds(1),
            ReadTimeout = TimeSpan.FromMilliseconds(1),
            MaximumProbeBytes = 1024,
            MaximumAnalyzeDuration = TimeSpan.FromMilliseconds(1),
        }.Validate();
        new FfmpegVideoOptions
        {
            MaximumWidth = 4096,
            MaximumHeight = 2160,
            MaximumFrameBytes = 16L << 20,
            DecoderThreads = 64,
            OpenTimeout = TimeSpan.FromMinutes(5),
            ReadTimeout = TimeSpan.FromMinutes(5),
            MaximumProbeBytes = 64L << 20,
            MaximumAnalyzeDuration = TimeSpan.FromSeconds(30),
        }.Validate();
    }

    private static void InvalidVideoBounds()
    {
        foreach (int value in new[] { int.MinValue, -1, 0, 4097, int.MaxValue })
            ExpectArgument(
                () => new FfmpegVideoOptions { MaximumWidth = value }.Validate(),
                nameof(FfmpegVideoOptions.MaximumWidth));
        foreach (int value in new[] { int.MinValue, -1, 0, 2161, int.MaxValue })
            ExpectArgument(
                () => new FfmpegVideoOptions { MaximumHeight = value }.Validate(),
                nameof(FfmpegVideoOptions.MaximumHeight));
        foreach (long value in new[] { long.MinValue, -1, 0, 2, (16L << 20) + 1, long.MaxValue })
            ExpectArgument(
                () => new FfmpegVideoOptions { MaximumFrameBytes = value }.Validate(),
                nameof(FfmpegVideoOptions.MaximumFrameBytes));
        foreach (int value in new[] { int.MinValue, -1, 0, 65, int.MaxValue })
            ExpectArgument(
                () => new FfmpegVideoOptions { DecoderThreads = value }.Validate(),
                nameof(FfmpegVideoOptions.DecoderThreads));
        foreach (long value in new[] { long.MinValue, -1, 0, 1023, (64L << 20) + 1, long.MaxValue })
            ExpectArgument(
                () => new FfmpegVideoOptions { MaximumProbeBytes = value }.Validate(),
                nameof(FfmpegVideoOptions.MaximumProbeBytes));
    }

    private static void InvalidTimeSpans()
    {
        TimeSpan[] timeoutValues =
        [
            TimeSpan.MinValue,
            TimeSpan.FromTicks(-1),
            TimeSpan.Zero,
            TimeSpan.FromTicks(TimeSpan.TicksPerMillisecond - 1),
            TimeSpan.FromMinutes(5) + TimeSpan.FromTicks(1),
            TimeSpan.MaxValue,
        ];
        foreach (TimeSpan value in timeoutValues)
        {
            ExpectArgument(
                () => new FfmpegVideoOptions { OpenTimeout = value }.Validate(),
                nameof(FfmpegVideoOptions.OpenTimeout));
            ExpectArgument(
                () => new FfmpegVideoOptions { ReadTimeout = value }.Validate(),
                nameof(FfmpegVideoOptions.ReadTimeout));
        }

        foreach (TimeSpan value in timeoutValues.Take(4)
                     .Concat([TimeSpan.FromSeconds(30) + TimeSpan.FromTicks(1), TimeSpan.MaxValue]))
            ExpectArgument(
                () => new FfmpegVideoOptions { MaximumAnalyzeDuration = value }.Validate(),
                nameof(FfmpegVideoOptions.MaximumAnalyzeDuration));
    }

    private static void ValidRtspBounds()
    {
        new FfmpegRtspOptions
        {
            InitialReconnectDelay = TimeSpan.Zero,
            MaximumReconnectDelay = TimeSpan.Zero,
            MaximumReconnectAttempts = 1,
        }.Validate();
        new FfmpegRtspOptions
        {
            InitialReconnectDelay = TimeSpan.FromMilliseconds(1),
            MaximumReconnectDelay = TimeSpan.FromMilliseconds(1),
            MaximumReconnectAttempts = 1,
        }.Validate();
        new FfmpegRtspOptions
        {
            InitialReconnectDelay = TimeSpan.FromSeconds(5),
            MaximumReconnectDelay = TimeSpan.FromSeconds(5),
            MaximumReconnectAttempts = 1000,
        }.Validate();
    }

    private static void InvalidRtspBounds()
    {
        ExpectArgument(
            () => new FfmpegRtspOptions { Decoder = null! }.Validate(),
            nameof(FfmpegRtspOptions.Decoder));

        TimeSpan[] invalid =
        [
            TimeSpan.MinValue,
            TimeSpan.FromTicks(TimeSpan.TicksPerMillisecond - 1),
            TimeSpan.FromSeconds(5) + TimeSpan.FromTicks(1),
            TimeSpan.MaxValue,
        ];
        foreach (TimeSpan value in invalid)
        {
            ExpectArgument(
                () => new FfmpegRtspOptions { InitialReconnectDelay = value }.Validate(),
                nameof(FfmpegRtspOptions.InitialReconnectDelay));
            ExpectArgument(
                () => new FfmpegRtspOptions { MaximumReconnectDelay = value }.Validate(),
                nameof(FfmpegRtspOptions.MaximumReconnectDelay));
        }

        ExpectArgument(
            () => new FfmpegRtspOptions
            {
                InitialReconnectDelay = TimeSpan.FromSeconds(2),
                MaximumReconnectDelay = TimeSpan.FromSeconds(1),
            }.Validate(),
            nameof(FfmpegRtspOptions.MaximumReconnectDelay));
        foreach (int value in new[] { int.MinValue, -1, 0, 1001, int.MaxValue })
            ExpectArgument(
                () => new FfmpegRtspOptions { MaximumReconnectAttempts = value }.Validate(),
                nameof(FfmpegRtspOptions.MaximumReconnectAttempts));
    }

    private static void InvalidLoaderOptions()
    {
        string nonexistentRoot = Path.Combine(
            Path.GetTempPath(), "maomi-missing-ffmpeg-" + Guid.NewGuid().ToString("N"));
        ExpectInvalidFfmpeg(() => FfmpegNativeLibrary.Initialize(
            nonexistentRoot, "not-a-rid", new FfmpegVideoOptions { MaximumWidth = 0 }),
            "invalid video options precede native qualification");
        ExpectInvalidFfmpeg(() => FfmpegNativeLibrary.Initialize(
            nonexistentRoot, "not-a-rid", new FfmpegVideoOptions(),
            new FfmpegRtspOptions { Decoder = null! }),
            "invalid RTSP options precede native qualification");
        ExpectInvalidFfmpeg(() => FfmpegNativeLibrary.Initialize(
            nonexistentRoot, "not-a-rid", null!, new FfmpegRtspOptions()),
            "null video options precede native qualification");
    }

    private static void ExpectInvalidFfmpeg(Action action, string description)
    {
        try
        {
            action();
        }
        catch (FfmpegVideoException error)
        {
            Check(error.Error == YoloVideoSourceError.InvalidArgument &&
                !error.IsRetryable && error.NativeStatus == 0 &&
                error.InnerException is null && error.Data.Count == 0,
                description + " is redacted InvalidArgument/false.");
            Check(error.Message ==
                    "FFmpeg video source error: InvalidArgument; nativeStatus=0; retryable=False.",
                description + " has a stable redacted message.");
            return;
        }

        throw new InvalidOperationException(description + " unexpectedly initialized.");
    }

    private static void ExpectArgument(Action action, string parameterName)
    {
        try
        {
            action();
        }
        catch (ArgumentException error)
        {
            Check(error.ParamName == parameterName,
                $"Expected parameter {parameterName}, got {error.ParamName ?? "<null>"}.");
            return;
        }
        catch (Exception error)
        {
            throw new InvalidOperationException(
                $"Expected ArgumentException for {parameterName}, got {error.GetType().Name}.", error);
        }

        throw new InvalidOperationException($"Expected ArgumentException for {parameterName}.");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }
}
