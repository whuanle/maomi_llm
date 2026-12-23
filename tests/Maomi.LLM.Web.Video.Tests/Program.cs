if (args is not ["--contracts"] and
    not ["--upload", _] and
    not ["--live-coordinator", _] and
    not ["--sse-stop", _] and
    not ["--retention"] and
    not ["--retention", _] and
    not ["--shutdown", _])
{
    Console.Error.WriteLine(
        "Usage: Maomi.LLM.Web.Video.Tests --contracts|--upload <model-directory>|--live-coordinator <model-directory>|--sse-stop <model-directory>|--retention [model-directory]|--shutdown <model-directory>");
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
else if (args is ["--live-coordinator", _])
{
    await YoloVideoSourceConfigurationTests.RunAsync();
    await YoloVideoLiveCoordinatorTests.RunAsync(args[1]);
}
else if (args is ["--sse-stop", _])
{
    await YoloVideoSseReplayTests.RunAsync(args[1]);
    await YoloVideoDeleteTests.RunAsync(args[1]);
    Console.WriteLine("PASS SSE replay/cooperative stop.");
}
else if (args is ["--retention"] or ["--retention", _])
{
    await YoloVideoRetentionTests.RunAsync(args.Length == 2 ? args[1] : null);
    Console.WriteLine("PASS terminal retention and eviction.");
}
else
{
    await YoloAdmissionTests.RunAsync(args[1]);
    await YoloVideoShutdownTests.RunAsync(args[1]);
    Console.WriteLine("PASS video-first host shutdown.");
}
