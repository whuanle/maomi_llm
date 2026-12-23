using System.Security.Cryptography;
using V4Q4 = Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;
using Q8 = Maomi.LLM.Runtime.Models.Jev.JevOS;

namespace Maomi.LLM.JevOS.Tests;

internal static class Program
{
    public static int Main(string[] args)
    {
        try { return Run(args); }
        catch (Exception error) { Console.Error.WriteLine($"FAIL {error}"); return 1; }
    }
    private static int Run(string[] args)
    {
        Dictionary<string, string> options = new(StringComparer.Ordinal);
        if (args.Length % 2 != 0) throw new ArgumentException("Options need values.");
        for (int i = 0; i < args.Length; i += 2)
            if (args[i] is not ("--suite" or "--model" or "--reference" or "--decision-reference" or "--json") || !options.TryAdd(args[i], args[i + 1])) throw new ArgumentException("Unknown or duplicate option.");
        string suite = options.GetValueOrDefault("--suite", "all");
        if (suite is "v4-int8" or "v5-int8") { Q8ActivationTests.Run(options, suite == "v5-int8"); return 0; }
        if (suite == "int8") { Int8Tests.Run(options); return 0; }
        if (suite == "quant-bench") { QuantTests.Run(true); return 0; }
        if (suite == "profiles") { ProfileTests.Run(options.GetValueOrDefault("--model")); return 0; }
        if (suite is not ("all" or "smoke" or "tokenizer" or "reference" or "resources" or "decisions" or "compatibility" or "inference" or "kernels" or "prefix-long" or "batch" or "reference-nofma" or "reference-parallel")) throw new ArgumentException("Unknown suite.");
        if (suite is "all" or "kernels") { Q8Tests.Run(); QuantTests.Run(false); MultiRowTests.Run(); }
        if (suite == "kernels") return 0;
        string path = options.GetValueOrDefault("--model", "G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf");
        string digest;
        long bytes;
        using (var file = File.OpenRead(path))
        {
            digest = Convert.ToHexStringLower(SHA256.HashData(file));
            bytes = file.Length;
        }
        return digest switch
        {
            Q8.JevOsRuntime.ModelSha256 when bytes == 942872288 => ModelTests.Run(path, suite, options),
            V4Q4.JevOsRuntime.ModelSha256 when bytes == 619289312 => Maomi.LLM.JevOS.Q4.Tests.ModelTests.Run(path, suite, options),
            _ => throw new InvalidDataException("Unexpected model length or SHA256.")
        };
    }
}
