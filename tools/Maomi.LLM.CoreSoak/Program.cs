using System.Diagnostics;
using System.Globalization;
using Maomi.LLM.CoreSoak;

internal static class Program
{
    public static int Main(string[] args)
    {
        Dictionary<string, string> parsed = new(StringComparer.Ordinal);
        if (args.Length != 6) return Usage();
        for (int i = 0; i < args.Length; i += 2)
            if (args[i] is not ("--fixtures" or "--duration-seconds" or "--output") || string.IsNullOrWhiteSpace(args[i + 1]) || !parsed.TryAdd(args[i], args[i + 1])) return Usage();
        if (!parsed.TryGetValue("--fixtures", out string? fixtures) || !Path.IsPathFullyQualified(fixtures) || !parsed.TryGetValue("--output", out string? output) || !Path.IsPathFullyQualified(output) || !parsed.TryGetValue("--duration-seconds", out string? duration) || !int.TryParse(duration, NumberStyles.None, CultureInfo.InvariantCulture, out int seconds) || seconds <= 0) return Usage();
        // Launchers verify their OS gate before starting/resuming this process. Timer precedes every fixture read.
        Stopwatch timer = Stopwatch.StartNew();
        ThreadPool.SetMinThreads(4, 4);
        try
        {
            using SoakProtocol protocol = new(fixtures);
            using SoakTelemetry telemetry = new(output);
            try
            {
                telemetry.Sample("start", timer, seconds, protocol);
                int nextMinute = 1;
                do
                {
                    protocol.Cycle();
                    while (timer.Elapsed.TotalSeconds >= nextMinute * 60.0)
                    {
                        telemetry.Sample("minute", timer, seconds, protocol, nextMinute); nextMinute++;
                    }
                } while (timer.Elapsed.TotalSeconds < seconds || (seconds == 3600 && protocol.Cycles < 100));
                protocol.Zero(); telemetry.Sample("final", timer, seconds, protocol); return 0;
            }
            catch (Exception error) { telemetry.Sample("failure", timer, seconds, protocol, failure: error); throw; }
        }
        catch (Exception error) { Console.Error.WriteLine(error); return 1; }
    }
    private static int Usage() { Console.Error.WriteLine("Usage: Maomi.LLM.CoreSoak --fixtures <absolute-directory> --duration-seconds <positive-integer> --output <absolute-new-jsonl>"); return 2; }
}
