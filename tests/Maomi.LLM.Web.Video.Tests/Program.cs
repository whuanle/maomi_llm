if (args is not ["--contracts"] and
    not ["--upload", _] and
    not ["--live-coordinator", _])
{
    Console.Error.WriteLine(
        "Usage: Maomi.LLM.Web.Video.Tests --contracts|--upload <model-directory>|--live-coordinator <model-directory>");
    Environment.ExitCode = 2;
    return;
}

if (args is ["--contracts"])
{
    YoloVideoWebJsonContractTests.Run();
}
else if (args is ["--upload", _])
{
    await YoloVideoUploadTests.RunAsync(args[1]);
    await YoloVideoUploadFailureTests.RunAsync(args[1]);
    Console.WriteLine("PASS Web video upload and cleanup.");
}
else
{
    await YoloVideoSourceConfigurationTests.RunAsync();
    await YoloVideoLiveCoordinatorTests.RunAsync(args[1]);
}
