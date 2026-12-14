using Maomi.LLM.Benchmarks;

try
{
    if (args.Contains("--translation")) return TranslationBenchmark.Run(args);
    if (args.Contains("--ocr-model")) return OcrBenchmark.Run(args);
    if (args.Contains("--ocr-catalog")) return OcrCompatibility.Run(args);
    return args.Contains("--jev-compatibility") ? JevCompatibilityBenchmark.Run(args) : args.Contains("--catalog") || args.Contains("--catalog-worker") ? CatalogBenchmark.Run(args) : BenchmarkApp.Run(args);
}
catch (Exception error) when (error is ArgumentException or IOException or InvalidDataException or UnauthorizedAccessException or System.Text.Json.JsonException or Maomi.LLM.Runtime.EngineException or OperationCanceledException)
{
    Console.Error.WriteLine(error.Message);
    Console.Error.WriteLine("Usage: Maomi.LLM.Benchmarks --provider jev|load|cancel|gemv|gemm|f16|q8|q4|all --mode scalar|auto|avx2 --threads 1 --sessions 1 --duration-ms 1000 --warmup 32 --width 384 --outputs 1536 --batch 16 --model path --json path --fma auto|disabled|required\nCatalog: --catalog catalog.lock.json --model-root G:/models/maomi-bench --json report.json [--require-executable true]");
    Console.Error.WriteLine("OCR: --ocr-model path --json report.json [--fixtures tests/fixtures/real-models/ocr --iterations 30 --warmup 3 --threads 1 --sessions 1 --mode auto|scalar|avx2]\nOCR compatibility: --ocr-catalog catalog.lock.json --model-root G:/models/maomi-bench --json report.json [--require-executable true]");
    return 2;
}
