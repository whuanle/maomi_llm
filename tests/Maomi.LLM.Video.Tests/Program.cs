if (args is not ["--contracts"] and
    not ["--ownership-geometry"] and
    not ["--managed-session"])
{
    Console.Error.WriteLine(
        "Usage: Maomi.LLM.Video.Tests --contracts|--ownership-geometry|--managed-session");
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
else
{
    using var fixture = new ManagedVideoFixture();
    await VideoQueueTests.RunAsync(fixture);
    await YoloVideoSessionTests.RunAsync(fixture);
}
