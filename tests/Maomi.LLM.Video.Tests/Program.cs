if (args is not ["--contracts"] and
    not ["--ownership-geometry"] and
    not ["--managed-session"] and
    not ["--abi"])
{
    Console.Error.WriteLine(
        "Usage: Maomi.LLM.Video.Tests --contracts|--ownership-geometry|--managed-session|--abi");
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
else if (args is ["--managed-session"])
{
    using var fixture = new ManagedVideoFixture();
    await VideoQueueTests.RunAsync(fixture);
    await YoloVideoSessionTests.RunAsync(fixture);
}
else
{
    FfmpegAbiTests.Run();
}
