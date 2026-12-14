using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Models.Decision;

public static class CpuDecisionBuffers
{
    private static readonly int[] Widths = [384, 384, 1152, 384, 384, 384, 384, 2304, 1536, 384, 384];
    public const int MaximumTokens = 512;
    public const int Bytes = 512 * 8064 * 4 + 512 * 4;
    public static int BytesFor(int capacity) => capacity is < 1 or > 8192 ? throw new ArgumentOutOfRangeException(nameof(capacity)) : checked(capacity * 8065 * 4);
    /// <summary>Scratch for the two closed encoders. Ten reusable hidden-width blocks and one score per token.
    /// The independent public slots exposed by At/Scores retain their original BytesFor contract.</summary>
    public static int EncoderBytesFor(int capacity) => capacity is < 1 or > 8192
        ? throw new ArgumentOutOfRangeException(nameof(capacity)) : checked(capacity * (10 * 384 + 1) * sizeof(float));
    public static Span<float> At(Span<byte> bytes, int slot, int rows, int width, int capacity = 512)
    {
        if ((uint)slot >= Widths.Length || rows < 0 || rows > capacity || width < 0 || width > Widths[slot]) throw new ArgumentOutOfRangeException(nameof(slot));
        int offset = 0; for (int i = 0; i < slot; i++) offset += capacity * Widths[i];
        return MemoryMarshal.Cast<byte, float>(bytes).Slice(offset, checked(rows * width));
    }
    public static Span<float> Scores(Span<byte> bytes, int capacity = 512) => MemoryMarshal.Cast<byte, float>(bytes).Slice(capacity * 8064, capacity);
}

/// <summary>Step-local public-Core tensor borrows. No scheduler, lease, session or arena ownership.</summary>
public readonly ref struct CpuDecisionMath(InferenceContext scope, CpuKernelDispatch kernels)
{
    private readonly InferenceContext _context = scope;
    private readonly DecisionProjection? _parallel;
    public CpuDecisionMath(InferenceContext scope, CpuKernelDispatch kernels, CpuScheduler? scheduler) : this(scope, kernels)
    {
        if (kernels.Mode == CpuKernelMode.Avx2 && scheduler is { MaxConcurrency: > 1 } &&
            scheduler.ActiveCompute < scheduler.MaxConcurrency)
            _parallel = new(scheduler, kernels);
    }
    public void Project(int slot, ReadOnlySpan<float> input, Span<float> output, int rows, int width, int columns, ReadOnlySpan<float> bias, CancellationToken token)
    {
        bool bf16 = _context.Profile.Tensors[slot].Type == 65536;
        _context.WithTensorBytes(slot, 0, checked(width * columns * (bf16 ? 2 : 4)), static (weights, state) =>
        {
            // Only contiguous, exact extents qualify. Preserve MatrixView validation
            // and support for larger caller buffers in the original public method.
            if (state.Rows > 0 && state.Width > 0 && state.Columns > 0 &&
                state.Input.Length == (long)state.Rows * state.Width &&
                state.Output.Length == (long)state.Rows * state.Columns)
            {
                if (state.Parallel?.TryRun(weights, state.Input, state.Output, state.Rows, state.Width,
                    state.Columns, state.BFloat16, state.Token) == true) return;
                bool projected = state.BFloat16
                    ? MappedLinear.TryBFloat16(state.Kernels, weights, state.Input, state.Output, state.Rows, false, state.Token)
                    : MappedLinear.TryFloat32(state.Kernels, weights, state.Input, state.Output, state.Rows, state.Token);
                if (projected) return;
            }
            if (state.BFloat16)
            {
                Span<float> tile = stackalloc float[8 * state.Width];
                BFloat16Kernels.Gemm(state.Kernels, weights, new(state.Input, state.Rows, state.Width, state.Width),
                    new(state.Output, state.Rows, state.Columns, state.Columns), tile, state.Token);
            }
            else state.Kernels.Gemm(new ReadOnlyMatrixView(MemoryMarshal.Cast<byte, float>(weights), state.Columns, state.Width, state.Width),
                new ReadOnlyMatrixView(state.Input, state.Rows, state.Width, state.Width), new MatrixView(state.Output, state.Rows, state.Columns, state.Columns), state.Token);
        }, new Projection(kernels, input, output, rows, width, columns, token, bf16, _parallel));
        if (!bias.IsEmpty)
        {
            if (bias.Length != columns) throw new ArgumentException("Bias shape mismatch.");
            for (int row = 0; row < rows; row++) for (int c = 0; c < columns; c++) { if ((c & 255) == 0) token.ThrowIfCancellationRequested(); output[row * columns + c] += bias[c]; }
        }
        Finite(output, token);
    }
    public void Embeddings(int slot, ReadOnlySpan<int> ids, Span<float> output, int width, int vocabulary, CancellationToken token)
    {
        bool bf16 = _context.Profile.Tensors[slot].Type == 65536;
        int bytes = bf16 ? 2 : 4;
        for (int i = 0; i < ids.Length; i++)
        {
            token.ThrowIfCancellationRequested(); if ((uint)ids[i] >= vocabulary) throw new ArgumentOutOfRangeException(nameof(ids));
            if (bf16) _context.WithTensorBytes(slot, (long)ids[i] * width * bytes, width * bytes,
                static (data, dest) => BFloat16Kernels.Decode(data, dest), output.Slice(i * width, width));
            else _context.WithTensorBytes(slot, (long)ids[i] * width * 4, width * 4, static (data, dest) => MemoryMarshal.Cast<byte, float>(data).CopyTo(dest), output.Slice(i * width, width));
        }
        Finite(output, token);
    }
    public static void Norm(ReadOnlySpan<float> input, Span<float> output, ReadOnlySpan<float> weight, ReadOnlySpan<float> bias,
        int rows, int width, float epsilon, CancellationToken token)
    {
        if (bias.IsEmpty) { Span<float> zero = stackalloc float[width]; zero.Clear(); TransformerKernels.LayerNorm(input, weight, zero, output, rows, width, epsilon, token); }
        else TransformerKernels.LayerNorm(input, weight, bias, output, rows, width, epsilon, token);
    }
    public static void Add(Span<float> target, ReadOnlySpan<float> value, CancellationToken token)
    { for (int i = 0; i < target.Length; i++) { if ((i & 255) == 0) token.ThrowIfCancellationRequested(); target[i] += value[i]; } Finite(target, token); }
    public static void Attention(ReadOnlySpan<float> q, int qStride, ReadOnlySpan<float> k, int kStride, ReadOnlySpan<float> v, int vStride,
        Span<float> output, Span<float> scratch, int tokens, int heads, int headWidth, ReadOnlySpan<int> positions, ReadOnlySpan<int> segments, bool local, CancellationToken token, CpuKernelDispatch? kernels = null)
        => SegmentAttention.Execute(q, qStride, k, kStride, v, vStride, output, scratch, tokens, heads, headWidth, positions, segments, local, token, kernels);
    public static void Finite(ReadOnlySpan<float> values, CancellationToken token)
    { for (int i = 0; i < values.Length; i++) { if ((i & 255) == 0) token.ThrowIfCancellationRequested(); if (!float.IsFinite(values[i])) throw new EngineException(EngineError.InvalidModelSchema, "Nonfinite model computation.", "weights"); } }
    internal readonly ref struct Projection(CpuKernelDispatch kernels, ReadOnlySpan<float> input, Span<float> output,
        int rows, int width, int columns, CancellationToken token, bool bf16, DecisionProjection? parallel)
    {
        internal readonly DecisionProjection? Parallel = parallel;
        internal readonly bool BFloat16 = bf16;
        internal readonly CpuKernelDispatch Kernels = kernels;
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output;
        internal readonly int Rows = rows, Width = width, Columns = columns;
        internal readonly CancellationToken Token = token;
    }
}
