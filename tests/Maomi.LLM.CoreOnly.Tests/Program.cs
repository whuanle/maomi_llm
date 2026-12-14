using Maomi.LLM.Runtime.Tests;
internal static class Program
{
    public static int Main(string[] args)
    {
        if(args.Length==2 && args[0]=="--fixtures") args=["--suite","all","--fixtures",args[1]];
        return TestRunner.Run(args,CoreSuiteRegistry.All,Console.Out,Console.Error);
    }
}
