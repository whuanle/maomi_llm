using System.Text.Json.Serialization;

namespace Maomi.LLM.Embedding.Benchmarks;

internal sealed record ModelMatrix(int SchemaVersion, ModelCase[] Models);
internal sealed record ModelCase(string Id, string Path, long Bytes, string Sha256, string SourceArchitecture,
    bool ExpectedSupported, string? ExpectedError, double MinimumF32Cosine);
internal sealed record TimingSample(double Milliseconds, long ManagedAllocatedBytes);
internal sealed record WorkloadReport(string Name, string InputSha256, int Tokens, int Sessions, int CpuPermits, int WarmupPerSession,
    int IterationsPerSession, double ElapsedSeconds, double RequestsPerSecond, double TokensPerSecond,
    double P50Ms, double P95Ms, double P99Ms, double ManagedBytesPerRun, double ProcessCpuSeconds,
    long ControlledWithSessionsBytes, long WorkingSetBeforeBytes, long WorkingSetAfterBytes, long PrivateBytes,
    int CpuHighWater, TimingSample[] Samples);
internal sealed class ModelReport
{
    public required ModelCase Model { get; init; }
    public string Status { get; set; } = "NotEvaluated";
    public string Format { get; set; } = "";
    public string? RuntimeArchitecture { get; set; }
    public string? Profile { get; set; }
    public string ActualMode { get; set; } = "";
    public bool Fma { get; set; }
    public string[] Issues { get; set; } = [];
    public string[] ValidationChecks { get; set; } = [];
    public double? MinimumF32Cosine { get; set; }
    public double VerificationMs { get; set; }
    public double InspectMs { get; set; }
    public double LoadMs { get; set; }
    public long LoadManagedBytes { get; set; }
    public double SessionCreationMs { get; set; }
    public double FirstInferenceMs { get; set; }
    public long FirstManagedBytes { get; set; }
    public long ModelControlledBytes { get; set; }
    public long ControlledHighWaterBytes { get; set; }
    public long ReservedAfterBytes { get; set; }
    public int ActiveSessionsAfter { get; set; }
    public WorkloadReport[] Workloads { get; set; } = [];
}
internal sealed record RunReport(string TimestampUtc, string Framework, string Os, string Architecture, string Cpu,
    int LogicalProcessors, string TieredCompilation, string TieredPgo, long StopwatchFrequency,
    Options Options, string MeasurementScope, ModelReport[] Models);

[JsonSerializable(typeof(ModelMatrix))]
[JsonSerializable(typeof(RunReport))]
[JsonSerializable(typeof(Options), TypeInfoPropertyName = "BenchmarkOptions")]
[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase,
    UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow)]
internal partial class ReportJsonContext : JsonSerializerContext;
