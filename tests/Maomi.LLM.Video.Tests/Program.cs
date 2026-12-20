if (args is not ["--contracts"] and
    not ["--ownership-geometry"] and
    not ["--image-view"] and
    not ["--managed-session"])
{
    Console.Error.WriteLine(
        "Usage: Maomi.LLM.Video.Tests --contracts|--ownership-geometry|--image-view|--managed-session");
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
else
{
    using var fixture = new ManagedVideoFixture();
    await VideoQueueTests.RunAsync(fixture);
    await YoloVideoSessionTests.RunAsync(fixture);
}
