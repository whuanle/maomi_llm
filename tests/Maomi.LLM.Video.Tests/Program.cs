if (args is not ["--contracts"] and
    not ["--ownership-geometry"] and
    not ["--image-view"] and
    not ["--managed-session"] and
    not ["--ffmpeg-abi"])
{
    Console.Error.WriteLine(
        "Usage: Maomi.LLM.Video.Tests --contracts|--ownership-geometry|--image-view|--managed-session|--ffmpeg-abi");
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
else
{
    FfmpegOptionTests.Run();
    FfmpegAbiContractTests.Run();
    FfmpegNativeLibraryTests.Run();
    FfmpegInterruptCallbackTests.Run();
    Console.WriteLine("PASS FFmpeg ABI and loader contract.");
}
