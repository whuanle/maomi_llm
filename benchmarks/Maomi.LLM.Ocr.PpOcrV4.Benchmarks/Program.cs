using Maomi.LLM.Benchmarks;

try
{
    if (args.Contains("--ocr-model")) return OcrBenchmark.Run(args);
    if (args.Contains("--ocr-catalog")) return OcrCompatibility.Run(args);
    throw new ArgumentException("Specify --ocr-model or --ocr-catalog and --json.");
}
catch (Exception error) when (error is ArgumentException or IOException or InvalidDataException or UnauthorizedAccessException or System.Text.Json.JsonException or Maomi.LLM.Runtime.EngineException or OperationCanceledException)
{
    Console.Error.WriteLine(error.Message);
    return 2;
}
