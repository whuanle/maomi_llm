using System.Text.Json.Serialization;

namespace Maomi.LLM.Benchmarks;

internal sealed record BenchmarkReport(string TimestampUtc, string Runtime, string Os, string Architecture, int LogicalProcessors,
    string ModeRequested, string ModeSelected, bool Fma, int Threads, int Sessions, int DurationMs, int Warmup,
    string ModelPath, string? ModelSha256, string SourceConfiguration, BenchmarkResult[] Results);
internal sealed record BenchmarkResult(string Provider, int Batch, int InputWidth, int OutputWidth, long Operations,
    double ElapsedSeconds, double ThroughputPerSecond, double FirstOperationUs, double P50Us, double P95Us, double P99Us,
    long MeasuredManagedAllocatedBytes, long ControlledHighWaterBytes, long ControlledReservedAfterBytes, int CpuHighWater,
    double ProcessCpuSeconds, long WorkingSetBytes, long PeakWorkingSetBytes, long PrivateBytes, double Checksum);

[JsonSerializable(typeof(BenchmarkReport))]
[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
internal partial class BenchmarkJsonContext : JsonSerializerContext;
