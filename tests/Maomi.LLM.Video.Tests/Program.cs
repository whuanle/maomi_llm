if (args is not ["--contracts"] and not ["--ownership-geometry"])
{
    Console.Error.WriteLine(
        "Usage: Maomi.LLM.Video.Tests --contracts|--ownership-geometry");
    Environment.ExitCode = 2;
    return;
}

if (args is ["--contracts"])
{
    VideoContractTests.Run();
}
else
{
    VideoOwnershipTests.Run();
    VideoGeometryTests.Run();
}
