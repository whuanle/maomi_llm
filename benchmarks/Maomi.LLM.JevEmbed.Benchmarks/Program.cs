using Maomi.LLM.JevEmbed.Benchmarks;

try { return Benchmark.Run(Options.Parse(args)); }
catch (Exception error)
{
    Console.Error.WriteLine($"FAIL {error.GetType().Name}: {error.Message}");
    return 2;
}
