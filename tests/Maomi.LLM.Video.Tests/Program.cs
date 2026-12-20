if (args is not ["--contracts"])
{
    Console.Error.WriteLine("Usage: Maomi.LLM.Video.Tests --contracts");
    Environment.ExitCode = 2;
    return;
}

VideoContractTests.Run();
