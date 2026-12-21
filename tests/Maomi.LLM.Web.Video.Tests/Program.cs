if (args is not ["--contracts"] and not ["--upload", _])
{
    Console.Error.WriteLine(
        "Usage: Maomi.LLM.Web.Video.Tests --contracts|--upload <model-directory>");
    Environment.ExitCode = 2;
    return;
}

if (args is ["--contracts"])
{
    YoloVideoWebJsonContractTests.Run();
}
else
{
    await YoloVideoUploadTests.RunAsync(args[1]);
    await YoloVideoUploadFailureTests.RunAsync(args[1]);
    Console.WriteLine("PASS Web video upload and cleanup.");
}
