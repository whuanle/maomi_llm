namespace Maomi.LLM.RealModel.Tests;

internal static class Program
{
    public static int Main(string[] args) => Execute(args, Console.Out, Console.Error);

    internal static int Execute(string[] args, TextWriter output, TextWriter error) => RunChecked(() =>
    {
        var options = Parse(args);
        var context = new RealAssetContext(options.Assets, options.Models, output, options.Fixtures);
        SuiteRegistry.Run(options.Suite, context);
    }, error);

    internal static int RunChecked(Action action, TextWriter error)
    {
        try { action(); return 0; }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException
            or InvalidDataException or OverflowException or System.Text.Json.JsonException)
        {
            error.WriteLine($"FAIL {ex.Message}");
            return 2;
        }
    }

    internal static RunnerOptions Parse(string[] args)
    {
        var values = new Dictionary<string, string>(StringComparer.Ordinal);
        for (int i = 0; i < args.Length; i += 2)
        {
            string flag = args[i];
            if (flag is not ("--suite" or "--assets" or "--models" or "--fixtures"))
                throw new ArgumentException($"Unknown flag: {flag}");
            if (i + 1 >= args.Length || args[i + 1].StartsWith("--", StringComparison.Ordinal)
                || string.IsNullOrWhiteSpace(args[i + 1]))
                throw new ArgumentException($"Missing value for {flag}");
            if (!values.TryAdd(flag, args[i + 1])) throw new ArgumentException($"Duplicate flag: {flag}");
        }
        foreach (string required in new[] { "--suite", "--assets", "--models" })
            if (!values.ContainsKey(required)) throw new ArgumentException($"Missing required flag: {required}");
        // Relative command-line arguments are normalized once. No other directory is searched.
        return new(values["--suite"], Path.GetFullPath(values["--assets"]), Path.GetFullPath(values["--models"]), Path.GetFullPath(values.GetValueOrDefault("--fixtures", "tests/fixtures")));
    }
}

internal sealed record RunnerOptions(string Suite, string Assets, string Models, string Fixtures);
