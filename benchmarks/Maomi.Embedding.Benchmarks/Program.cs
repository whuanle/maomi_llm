using Maomi.Embedding.Benchmarks;
using Maomi.Runtime;

try { return EmbeddingBenchmark.Run(Options.Parse(args)); }
catch (Exception error) when (error is ArgumentException or IOException or InvalidDataException or UnauthorizedAccessException
    or System.Text.Json.JsonException or EngineException or InvalidOperationException or AggregateException
    or OperationCanceledException or TimeoutException)
{
    Console.Error.WriteLine($"FAIL {error.Message}");
    return 2;
}
