using Maomi.LLM.Benchmarks;

try { return args.Contains("--jev-compatibility") ? JevCompatibilityBenchmark.Run(args) : BenchmarkApp.Run(args); }
catch (Exception error) when (error is ArgumentException or IOException or InvalidDataException or UnauthorizedAccessException or System.Text.Json.JsonException or Maomi.LLM.Runtime.EngineException)
{
    Console.Error.WriteLine(error.Message);
    Console.Error.WriteLine("JEV compatibility: --jev-compatibility model.gguf --expect supported|rejected --metadata-mb 16 --json report.json\nBench: --provider jev|load|cancel --model model.gguf --mode scalar|auto --threads 1 --sessions 1 --duration-ms 1000 --warmup 256 --json report.json");
    return 2;
}
