using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Kernels.X86;

namespace Maomi.LLM.Runtime.Execution;

/// <summary>Immutable per-engine selection. No global mutable ISA overrides. Prepare before loading any model.</summary>
public sealed partial class CpuKernelDispatch
{
    private CpuKernelDispatch(CpuKernelMode mode, bool fma, bool allowFp32)
    {
        Mode = mode;
        UsesFma = fma;
        AllowFp32Accumulation = allowFp32;
    }
    public bool AllowFp32Accumulation { get; }
    public bool UsesFp32Fma => AllowFp32Accumulation && UsesFma && Mode == CpuKernelMode.Avx2 && Avx2.IsSupported && Fma.IsSupported;
    /// <summary>True when automatic dispatch permits AVX-512 kernels with FP32 FMA accumulation.</summary>
    public bool UsesFp32Avx512 => UsesFp32Fma && AllowAvx512;
    public CpuKernelMode Mode { get; }
    public bool UsesFma { get; }
    internal bool AllowAvx512 { get; private init; }
    public static CpuKernelDispatch Prepare(CpuKernelOptions? options = null) => Prepare(options ?? new(), Avx2.IsSupported, Fma.IsSupported);
    // Test-only capability seam, not a mutable runtime override.
    internal static CpuKernelDispatch Prepare(CpuKernelOptions options, bool avx2, bool fma)
    {
        if (!Enum.IsDefined(options.Mode) || !Enum.IsDefined(options.Fma)) throw new ArgumentOutOfRangeException(nameof(options));
        if (options.Mode == CpuKernelMode.Avx2 && !avx2) throw new EngineException(EngineError.UnsupportedInstructionSet, "AVX2 was required but is unavailable.", "cpu.avx2");
        bool useAvx = options.Mode != CpuKernelMode.Scalar && avx2;
        if (options.Fma == FmaMode.Required && (!useAvx || !fma)) throw new EngineException(EngineError.UnsupportedInstructionSet, "FMA was required but is unavailable for the selected kernel mode.", "cpu.fma");
        return new(useAvx ? CpuKernelMode.Avx2 : CpuKernelMode.Scalar, useAvx && fma && options.Fma != FmaMode.Disabled, options.AllowFp32Accumulation)
        {
            AllowAvx512 = options.Mode == CpuKernelMode.Auto && useAvx && Avx512F.IsSupported
        };
    }
    public int DotI8(ReadOnlySpan<sbyte> left, ReadOnlySpan<sbyte> right)
    {
        if (Mode == CpuKernelMode.Avx2) return Avx2IntegerKernels.Dot(left, right);
        if (left.Length != right.Length) throw new ArgumentException("Dot length mismatch.");
        int sum = 0; for (int i = 0; i < left.Length; i++) sum = unchecked(sum + left[i] * right[i]); return sum;
    }
    public float Dot(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        if (Mode == CpuKernelMode.Avx2) return Avx2FloatKernels.Dot(left, right, UsesFma);
        if (left.Length != right.Length) throw new ArgumentException("Dot length mismatch.");
        float sum = 0; for (int i = 0; i < left.Length; i++) sum += left[i] * right[i]; return sum;
    }
    /// <summary>One encoded row with exact encoded extent. Bounded 32-float decode scratch; no whole-row expansion.</summary>
    public float Dot(ReadOnlySpan<byte> weights, WeightEncoding encoding, ReadOnlySpan<float> input)
    {
        int stride = encoding switch { WeightEncoding.F32 => checked(input.Length * 4), WeightEncoding.F16 => checked(input.Length * 2), WeightEncoding.Q4_0 => checked(input.Length / 32 * 18), WeightEncoding.Q8_0 => checked(input.Length / 32 * 34), _ => throw new ArgumentOutOfRangeException(nameof(encoding)) };
        if (weights.Length != stride) throw new ArgumentException("Encoded dot length mismatch.");
        EncodedMatrixView matrix = new(weights, encoding, 1, input.Length, stride); Span<float> output = stackalloc float[1];
        Gemv(matrix, input, output); return output[0];
    }
    public void Gemv(ReadOnlyMatrixView weights, ReadOnlySpan<float> input, Span<float> output, CancellationToken cancellationToken = default)
    { if (Mode == CpuKernelMode.Avx2) Avx2FloatKernels.Gemv(weights, input, output, UsesFma, cancellationToken); else FloatKernels.Gemv(weights, input, output, cancellationToken); }
    public void Gemv(EncodedMatrixView weights, ReadOnlySpan<float> input, Span<float> output, CancellationToken cancellationToken = default)
    { if (Mode == CpuKernelMode.Avx2) Avx2FloatKernels.Gemv(weights, input, output, UsesFma, cancellationToken); else QuantizedKernels.Gemv(weights, input, output, cancellationToken); }
    public void Gemm(ReadOnlyMatrixView weights, ReadOnlyMatrixView activation, MatrixView destination, CancellationToken cancellationToken = default)
    { if (Mode == CpuKernelMode.Avx2) Avx2FloatKernels.Gemm(weights, activation, destination, UsesFma, cancellationToken); else FloatKernels.Gemm(weights, activation, destination, cancellationToken); }
    public void Gemm(EncodedMatrixView weights, ReadOnlyMatrixView activation, MatrixView destination, CancellationToken cancellationToken = default)
    { if (Mode == CpuKernelMode.Avx2) Avx2FloatKernels.Gemm(weights, activation, destination, UsesFma, cancellationToken); else QuantizedKernels.Gemm(weights, activation, destination, cancellationToken); }
}
