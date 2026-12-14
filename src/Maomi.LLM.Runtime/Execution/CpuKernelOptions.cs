namespace Maomi.LLM.Runtime.Execution;

public enum CpuKernelMode { Auto, Scalar, Avx2 }
public enum FmaMode { Auto, Disabled, Required }

/// <summary>Immutable preparation policy. FMA changes floating reduction rounding, never integer semantics.</summary>
public sealed record CpuKernelOptions
{
    public CpuKernelMode Mode { get; init; } = CpuKernelMode.Auto;
    /// <summary>Allow supported kernels to accumulate in FP32 and use SIMD activation approximations. May change rounded outputs.
    /// The default retains the original accumulation precision.</summary>
    public bool AllowFp32Accumulation { get; init; }
    public FmaMode Fma { get; init; } = FmaMode.Auto;
}
