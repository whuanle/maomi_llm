using Maomi.LLM.Runtime.Formats.Gguf;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Formats.Safetensors;

namespace Maomi.LLM.Runtime;

public sealed record EngineOptions
{
    public long MaxControlledBytes { get; init; } = 64 * 1024 * 1024;
    public int MaxSessions { get; init; } = 128;
    public GgufReadLimits GgufReadLimits { get; init; } = new();
    public SafetensorsReadLimits SafetensorsReadLimits { get; init; } = new();
    public CpuKernelOptions CpuKernels { get; init; } = new();
    public int MaxCpuConcurrency { get; init; } = 1;
    public int MaxQueuedCompute { get; init; } = 128;
    /// <summary>Allow one auxiliary SHA-256 thread for large model files on Windows and Linux when MaxCpuConcurrency is at least two.
    /// This applies during loading and inspection, outside the inference scheduler. Defaults to serial verification.</summary>
    public bool EnableModelReadAhead { get; init; }
    /// <summary>Optional full-file verification on the same read handle before validation/mapping.</summary>
    public string? ExpectedModelSha256 { get; init; }
    /// <summary>Host-selected relative companion, never selected by model metadata.</summary>
    public string SafetensorsConfigFile { get; init; } = "config.json";

    internal void Validate()
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(SafetensorsConfigFile);
        if (ExpectedModelSha256 is { } digest) ModelIntegrity.ValidateDigest(digest);
        if (MaxControlledBytes <= 0 || MaxSessions <= 0)
            throw new ArgumentOutOfRangeException(nameof(EngineOptions));
        ArgumentNullException.ThrowIfNull(GgufReadLimits);
        ArgumentNullException.ThrowIfNull(SafetensorsReadLimits);
        ArgumentNullException.ThrowIfNull(CpuKernels);
        GgufReadLimits.Validate();
        SafetensorsReadLimits.Validate();
        ArgumentOutOfRangeException.ThrowIfLessThan(MaxCpuConcurrency, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(MaxQueuedCompute);
    }
}
