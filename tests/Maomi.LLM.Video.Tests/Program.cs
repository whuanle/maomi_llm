if (args is not ["--contracts"] and
    not ["--ownership-geometry"] and
    not ["--image-view"] and
    not ["--managed-session"] and
    not ["--ffmpeg-fixtures"] and
    not ["--ffmpeg-generate-rtsp-fixture"] and
    not ["--ffmpeg-rtsp", _] and
    not ["--ffmpeg-file", _] and
    not ["--media-convenience", _] and
    not ["--ffmpeg-abi"])
{
    Console.Error.WriteLine(
        "Usage: Maomi.LLM.Video.Tests --contracts|--ownership-geometry|--image-view|--managed-session|--ffmpeg-fixtures|--ffmpeg-generate-rtsp-fixture|--ffmpeg-rtsp <model-directory>|--ffmpeg-file <model-directory>|--media-convenience <model-directory>|--ffmpeg-abi");
    Environment.ExitCode = 2;
    return;
}

if (args is ["--contracts"])
{
    VideoContractTests.Run();
}
else if (args is ["--ownership-geometry"])
{
    VideoOwnershipTests.Run();
    VideoGeometryTests.Run();
}
else if (args is ["--image-view"])
{
    VideoImageViewTests.Run();
}
else if (args is ["--managed-session"])
{
    using var fixture = new ManagedVideoFixture();
    await VideoQueueTests.RunAsync(fixture);
    await YoloVideoSessionTests.RunAsync(fixture);
}
else if (args is ["--ffmpeg-fixtures"])
{
    FfmpegFixtureManifestTests.RunFixtures();
}
else if (args is ["--ffmpeg-generate-rtsp-fixture"])
{
    using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop.FfmpegNativeLifetime
        nativeLifetime =
            Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop.FfmpegNativeLibrary.Initialize(
                Path.Combine(AppContext.BaseDirectory, "ffmpeg"), GetHostRuntimeIdentifier());
    FfmpegRtspFixtureGenerator.Run(Environment.CurrentDirectory);
}
else if (args is ["--ffmpeg-rtsp", string rtspModelDirectory])
{
    using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop.FfmpegNativeLifetime
        nativeLifetime =
            Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop.FfmpegNativeLibrary.Initialize(
                Path.Combine(AppContext.BaseDirectory, "ffmpeg"), GetHostRuntimeIdentifier());
    FfmpegFixtureSet fixtures = await FfmpegFixtureManifestTests.RunAsync(rtspModelDirectory);
    await FfmpegRtspTests.RunAsync(fixtures, rtspModelDirectory, CancellationToken.None);
    await FfmpegRtspFailureTests.RunAsync(fixtures, CancellationToken.None);
    await FfmpegCancellationTests.RunAsync(fixtures, rtspModelDirectory, CancellationToken.None);
    Console.WriteLine("PASS FFmpeg RTSP reconnect and cancellation.");
}
else if (args is ["--ffmpeg-file", string modelDirectory])
{
    using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop.FfmpegNativeLifetime
        nativeLifetime =
            Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop.FfmpegNativeLibrary.Initialize(
                Path.Combine(AppContext.BaseDirectory, "ffmpeg"), GetHostRuntimeIdentifier());
    FfmpegFixtureSet fixtures = await FfmpegFixtureManifestTests.RunAsync(modelDirectory);
    IReadOnlyList<FfmpegParityEvidence> evidence =
        await FfmpegFileDecodeTests.RunAsync(fixtures, modelDirectory, CancellationToken.None);
    await FfmpegFailureMappingTests.RunAsync(fixtures, CancellationToken.None);
    FfmpegImageParityTests.Run(fixtures, evidence, modelDirectory);
}
else if (args is ["--media-convenience", string mediaModelDirectory])
{
    await YoloMediaConvenienceTests.RunAsync(mediaModelDirectory);
}
else
{
    FfmpegOptionTests.Run();
    FfmpegAbiContractTests.Run();
    FfmpegNativeLibraryTests.Run();
    FfmpegInterruptCallbackTests.Run();
    Console.WriteLine("PASS FFmpeg ABI and loader contract.");
}

static string GetHostRuntimeIdentifier()
{
    if (System.Runtime.InteropServices.RuntimeInformation.OSArchitecture !=
        System.Runtime.InteropServices.Architecture.X64)
    {
        throw new PlatformNotSupportedException("FFmpeg video support requires an x64 host.");
    }

    if (OperatingSystem.IsWindows())
        return "win-x64";
    if (OperatingSystem.IsLinux())
        return "linux-x64";

    throw new PlatformNotSupportedException("FFmpeg video support requires win-x64 or linux-x64.");
}
