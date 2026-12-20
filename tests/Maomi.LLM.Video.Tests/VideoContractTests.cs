using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime.Models.Vision.Video;

internal static class VideoContractTests
{
    public static void Run()
    {
        var timestamp = new YoloVideoTimestamp(3003, 1, 1, 30_000);
        Check(timestamp.RawValue == 3003 && timestamp.EpochValue == 1,
            "Raw and epoch timestamps remain distinct.");
        Check(Math.Abs(timestamp.SecondsFromEpoch - 1d / 30_000d) < 1e-12,
            "Epoch time uses the frozen rational time base.");

        var geometry = new YoloVideoGeometry(
            3840, 2160, 3840, 2160, 1920, 1080, 5760, 90, 1, 1);
        Check(geometry.PixelExtentBytes == 6_220_800,
            "Pixel extent includes stride and the final packed row.");
        var frame = new YoloVideoFrameInfo(7, 2, timestamp, 1234, geometry);
        Check(frame.SequenceNumber == 7 && frame.ConnectionEpoch == 2 &&
            frame.PresentationTimestamp == timestamp && frame.MonotonicArrivalTicks == 1234,
            "Frame metadata preserves source identity and clocks.");
        var source = new YoloVideoSourceInfo(
            geometry, 16L << 20, 30, TimeSpan.FromSeconds(2));
        Check(source.MaximumFrameBytes == 16L << 20,
            "Source advertises the conservative native frame cap.");

        var transition = new YoloVideoSourceTransition(
            YoloVideoReadKind.Reconnecting, 2, 3,
            YoloVideoReconnectReason.ReadTimeout, TimeSpan.FromMilliseconds(250));
        Check(transition.Kind == YoloVideoReadKind.Reconnecting &&
            transition.ConnectionEpoch == 2 && transition.Attempt == 3 &&
            transition.Reason == YoloVideoReconnectReason.ReadTimeout &&
            transition.RetryDelay == TimeSpan.FromMilliseconds(250),
            "Reconnect transitions preserve all diagnostic fields.");
        Check(JsonSerializer.Serialize(
                YoloVideoReconnectReason.NetworkIo,
                VideoContractJsonContext.Default.YoloVideoReconnectReason) == "\"NetworkIo\"",
            "Reconnect reasons use the AOT-safe string enum converter.");

        var offline = new YoloVideoOptions();
        var live = new YoloVideoOptions { Mode = YoloVideoMode.Live };
        Check(offline.Mode == YoloVideoMode.Offline && offline.Detection is not null &&
            offline.TargetFramesPerSecond is null,
            "Offline detection defaults are frozen.");
        Check(offline.OverflowPolicy == YoloVideoOverflowPolicy.Block,
            "Offline policy is Block.");
        Check(live.OverflowPolicy == YoloVideoOverflowPolicy.DropOldest,
            "Live policy is DropOldest.");
        Check(typeof(YoloVideoOptions).GetProperty("OverflowPolicy")?.SetMethod is null,
            "OverflowPolicy is derived and cannot be assigned.");
        Check(live.MaximumQueuedFrames == 1 && live.MaximumOwnedBytes == 32L << 20 &&
            live.MaximumFrameAge == TimeSpan.FromMilliseconds(750),
            "Frozen queue, byte, and age defaults.");

        offline.Validate();
        live.Validate();
        new YoloVideoOptions
        {
            MaximumQueuedFrames = int.MaxValue - 1,
            MaximumOwnedBytes = 1,
            MaximumFrameAge = TimeSpan.MinValue,
            TargetFramesPerSecond = 0.001,
        }.Validate();
        new YoloVideoOptions
        {
            Mode = YoloVideoMode.Live,
            MaximumQueuedFrames = 1,
            MaximumOwnedBytes = long.MaxValue,
            MaximumFrameAge = TimeSpan.FromTicks(1),
            TargetFramesPerSecond = double.MaxValue,
        }.Validate();

        foreach (int value in new[] { int.MinValue, -1, 0, int.MaxValue })
            ExpectArgument<ArgumentOutOfRangeException>(
                () => new YoloVideoOptions { MaximumQueuedFrames = value }.Validate(),
                nameof(YoloVideoOptions.MaximumQueuedFrames), "Invalid maximum queued frames.");
        foreach (long value in new[] { long.MinValue, -1, 0 })
            ExpectArgument<ArgumentOutOfRangeException>(
                () => new YoloVideoOptions { MaximumOwnedBytes = value }.Validate(),
                nameof(YoloVideoOptions.MaximumOwnedBytes), "Invalid maximum owned bytes.");
        foreach (TimeSpan value in new[] { TimeSpan.MinValue, TimeSpan.FromTicks(-1), TimeSpan.Zero })
            ExpectArgument<ArgumentOutOfRangeException>(
                () => new YoloVideoOptions
                {
                    Mode = YoloVideoMode.Live,
                    MaximumFrameAge = value,
                }.Validate(),
                nameof(YoloVideoOptions.MaximumFrameAge), "Invalid live maximum frame age.");

        YoloVideoOptions invalidMode = new() { Mode = (YoloVideoMode)int.MaxValue };
        ExpectArgument<ArgumentOutOfRangeException>(
            () => invalidMode.Validate(), nameof(YoloVideoOptions.Mode), "Invalid video mode.");
        ExpectArgument<ArgumentOutOfRangeException>(
            () => _ = invalidMode.OverflowPolicy,
            nameof(YoloVideoOptions.Mode), "Invalid derived overflow policy mode.");

        foreach (double value in new[]
        {
            0d,
            -1d,
            double.NaN,
            double.PositiveInfinity,
            double.NegativeInfinity,
        })
            ExpectArgument<ArgumentOutOfRangeException>(
                () => new YoloVideoOptions { TargetFramesPerSecond = value }.Validate(),
                nameof(YoloVideoOptions.TargetFramesPerSecond), "Invalid target frames per second.");
        ExpectArgument<ArgumentNullException>(
            () => new YoloVideoOptions { Detection = null! }.Validate(),
            nameof(YoloVideoOptions.Detection), "Detection options are required.");

        var statistics = new YoloVideoStatistics(
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14);
        Check(statistics.FramesRead == 1 && statistics.PeakOwnedBytes == 14,
            "Statistics preserve exact bounded pipeline counters.");
        var error = new YoloVideoSourceException(
            YoloVideoSourceError.ContractViolation, isRetryable: false);
        Check(error.Error == YoloVideoSourceError.ContractViolation &&
            !error.IsRetryable &&
            error.Message == "Yolo video source error: ContractViolation; retryable=False.",
            "Source fault exposes only the stable typed diagnostic.");

        Check(Enum.GetNames<YoloVideoReadKind>().SequenceEqual([
                "Frame", "Connected", "Reconnecting", "Reconnected", "EndOfStream"]),
            "Source read kinds are exact.");
        Check(Enum.GetNames<YoloVideoReconnectReason>().SequenceEqual([
                "None", "NetworkIo", "ReadTimeout", "OpenTimeout", "EndOfStream"]),
            "Reconnect reasons are exact.");
        Check(Enum.GetNames<YoloVideoMode>().SequenceEqual(["Offline", "Live"]),
            "Video modes are exact.");
        Check(Enum.GetNames<YoloVideoOverflowPolicy>().SequenceEqual(["Block", "DropOldest"]),
            "Overflow policies are exact.");
        Check(Enum.GetNames<YoloVideoEventKind>().SequenceEqual(["Frame", "Transition"]),
            "Session event kind has no competing terminal member.");
        Check(Enum.GetNames<YoloVideoSourceError>().SequenceEqual([
                "InvalidArgument", "AbiMismatch", "InvalidState", "IoError",
                "AuthenticationError", "Unsupported", "UnsupportedFormatChange",
                "FormatError", "DecodeError", "Timeout", "LimitExceeded",
                "InternalError", "ContractViolation", "ReconnectAttemptsExceeded"]),
            "Source error classifications are exact.");

        Console.WriteLine("PASS YOLO video public contracts.");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException("Test assertion failed: " + message);
    }

    private static TException Expect<TException>(Action action, string message)
        where TException : Exception
    {
        try { action(); }
        catch (Exception error)
        {
            if (error.GetType() != typeof(TException))
                throw new InvalidOperationException(
                    $"Expected exact {typeof(TException).Name}, got {error.GetType().Name}: {message}",
                    error);
            return (TException)error;
        }
        throw new InvalidOperationException($"Expected {typeof(TException).Name}: {message}");
    }

    private static TException ExpectArgument<TException>(
        Action action,
        string parameterName,
        string message)
        where TException : ArgumentException
    {
        TException error = Expect<TException>(action, message);
        if (error.ParamName != parameterName)
            throw new InvalidOperationException(
                $"Expected parameter {parameterName}, got {error.ParamName ?? "<null>"}: {message}");
        return error;
    }
}

[JsonSerializable(typeof(YoloVideoReconnectReason))]
internal partial class VideoContractJsonContext : JsonSerializerContext
{
}
