using System.Text.Json.Serialization;

namespace Maomi.LLM.JevEmbed.Benchmarks;

internal sealed record ModelCase(string Id, string RelativePath, long Bytes, string Sha256, int Dimensions, string ExpectedProfile);
internal readonly record struct TimingSample(int Worker, int Iteration, double Milliseconds, long ManagedAllocatedBytes, int ActualTokens);
internal sealed record ValidationWorkload(string Name, string InputSha256, int ExpectedTokens, int ActualTokens, int Dimensions, bool Truncated);
internal sealed record WorkloadReport(string Name, string Input, string InputSha256, int ExpectedTokens, int ActualTokens,
    int Dimensions, bool Truncated, int Sessions, int CpuPermits, int WarmupPerSession, int IterationsPerSession,
    double ElapsedSeconds, double RequestsPerSecond, double TokensPerSecond, double P50Ms, double P95Ms, double P99Ms,
    double ManagedBytesPerRun, double ProcessCpuSeconds, long ControlledWithSessionsBytes,
    long WorkingSetBeforeBytes, long WorkingSetAfterBytes, long PrivateBytesAfter, long ProcessPeakWorkingSetBytes,
    int CpuHighWater, TimingSample[] Samples);
internal sealed class ModelReport
{
    public required ModelCase Model { get; init; }
    public string Status { get; set; } = "NotRun";
    public string? Error { get; set; }
    public string? ActualSha256 { get; set; }
    public string? Format { get; set; }
    public string? Architecture { get; set; }
    public string? Profile { get; set; }
    public string? ModeRequested { get; set; }
    public string? ActualMode { get; set; }
    public string FmaRequested { get; init; } = "Disabled";
    public bool FmaActual { get; set; }
    public string Arithmetic { get; init; } = "F32 weights/activations; dense selected Core GEMM; attention stable Scalar double reduction per head; other model helpers F32/double reductions; CPU only";
    public string[] Diagnostics { get; set; } = [];
    public string[] ValidationChecks { get; set; } = [];
    public List<ValidationWorkload> ValidatedWorkloads { get; } = [];
    public double? VerificationMs { get; set; }
    public double? InspectMs { get; set; }
    public double? LoadMs { get; set; }
    public double? SessionCreationMs { get; set; }
    public double? FirstRunMs { get; set; }
    public long ModelControlledBytes { get; set; }
    public long ModelMappedBytes { get; set; }
    public long ControlledHighWaterBytes { get; set; }
    public long ReservedAfterBytes { get; set; }
    public int ActiveSessionsAfter { get; set; }
    public List<WorkloadReport> Workloads { get; } = [];
}
internal sealed record RunReport(int SchemaVersion, string Status, string? Error, string TimestampUtc, string Framework,
    string Os, string Architecture, string Cpu, int LogicalProcessors, string TieredCompilation, string TieredPgo,
    long StopwatchFrequency, Options Options, string MeasurementScope, ModelReport[] Models);

[JsonSerializable(typeof(RunReport))]
[JsonSerializable(typeof(Options), TypeInfoPropertyName = "BenchmarkOptions")]
[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
internal partial class ReportJsonContext : JsonSerializerContext;
