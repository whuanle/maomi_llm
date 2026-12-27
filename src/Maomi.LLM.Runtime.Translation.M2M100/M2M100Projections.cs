using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;
using static Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100Profile;

namespace Maomi.LLM.Runtime.Models.Translation.M2M100;

internal readonly ref partial struct M2M100Model
{
    private void Embed(scoped ReadOnlySpan<int> ids, int past, Span<float> output)
    {
        int nonPadding = past;
        for (int row = 0; row < ids.Length; row++)
        {
            ct.ThrowIfCancellationRequested();
            int token = ids[row];
            int position = token == PaddingId ? PaddingId : ++nonPadding + PaddingId;
            var state = new EmbeddingRow(constants.PositionEmbeddings.Slice(position * HiddenSize, HiddenSize),
                output.Slice(row * HiddenSize, HiddenSize));
            context.WithTensorBytes(weights.Shared, (long)token * HiddenSize * sizeof(float), HiddenSize * sizeof(float),
                static (bytes, row) =>
                {
                    var embedding = MemoryMarshal.Cast<byte, float>(bytes);
                    for (int d = 0; d < HiddenSize; d++) row.Output[d] = embedding[d] * 32f + row.Position[d];
                }, state);
        }
    }

    internal readonly ref struct EmbeddingRow(ReadOnlySpan<float> position, Span<float> output)
    {
        internal readonly ReadOnlySpan<float> Position = position;
        internal readonly Span<float> Output = output;
    }

    private void Project(M2M100Weights.Pair linear, ReadOnlySpan<float> input, Span<float> output, int rows, bool relu = false)
    {
        Multiply(linear.Weight, input, output, rows);
        context.WithTensorBytes(linear.Bias, 0, output.Length / rows * sizeof(float), static (bytes, s) =>
        {
            var bias = MemoryMarshal.Cast<byte, float>(bytes);
            for (int r = 0; r < s.Rows; r++)
            {
                var row = s.Output.Slice(r * bias.Length, bias.Length);
                int i = 0;
#if NET9_0_OR_GREATER
                if (s.Kernels.Mode != CpuKernelMode.Scalar && Vector256.IsHardwareAccelerated)
                {
                    for (; i <= row.Length - 8; i += 8)
                    {
                        if ((i & 1023) == 0) s.Token.ThrowIfCancellationRequested();
                        var sum = Vector256.LoadUnsafe(ref row[i]) + Vector256.LoadUnsafe(ref MemoryMarshal.GetReference(bias), (nuint)i);
                        if (s.Relu) sum = Vector256.Max(Vector256<float>.Zero, sum);
                        sum.StoreUnsafe(ref row[i]);
                    }
                }
#endif
                for (; i < row.Length; i++)
                {
                    if ((i & 1023) == 0) s.Token.ThrowIfCancellationRequested();
                    float sum = row[i] + bias[i];
                    row[i] = s.Relu ? MathF.Max(0, sum) : sum;
                }
            }
        }, new ProjectionState(kernels, rows, input, output, ct, relu));
    }

    private void Multiply(int slot, ReadOnlySpan<float> input, Span<float> output, int rows)
    {
        if (rows is 2 or 3 && constants.Vocabulary is not null && constants.Packed?[slot] is { } multiple)
        {
            CompactDecoderProjection.ProjectBatch(multiple, input, output, rows, input.Length / rows, ct);
            return;
        }
        if (rows == 1 && packed is not null && constants.Packed?[slot] is { } compact)
        {
            packed.Project(compact, input, output, ct);
            return;
        }
        int inputWidth = input.Length / rows, outputWidth = output.Length / rows;
        context.WithTensorBytes(slot, 0, checked(inputWidth * outputWidth * sizeof(float)), static (bytes, s) =>
        {
            if (s.Parallel?.TryProject(bytes, s.Input, s.Output, s.Rows, s.Token) == true) return;
            if (M2M100EncoderProjection.TryProject(s.Kernels, bytes, s.Input, s.Output, s.Rows, s.Token)) return;
            if (MappedLinear.TryFloat32(s.Kernels, bytes, s.Input, s.Output, s.Rows, s.Token)) return;
            int width = s.Input.Length / s.Rows, outputs = s.Output.Length / s.Rows;
            var matrix = new ReadOnlyMatrixView(MemoryMarshal.Cast<byte, float>(bytes), outputs, width, width);
            if (s.Rows == 1)
                s.Kernels.Gemv(matrix, s.Input, s.Output, s.Token);
            else
                s.Kernels.Gemm(matrix, new(s.Input, s.Rows, width, width), new(s.Output, s.Rows, outputs, outputs), s.Token);
        }, new ProjectionState(kernels, rows, input, output, ct, parallel: parallel));
    }

    internal readonly ref struct ProjectionState(CpuKernelDispatch kernels, int rows, ReadOnlySpan<float> input,
        Span<float> output, CancellationToken token, bool relu = false, Float32ParallelProjection? parallel = null)
    {
        internal readonly Float32ParallelProjection? Parallel = parallel;
        internal readonly bool Relu = relu;
        internal readonly CpuKernelDispatch Kernels = kernels;
        internal readonly int Rows = rows;
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output;
        internal readonly CancellationToken Token = token;
    }

    private void Normalize(M2M100Weights.Pair norm, ReadOnlySpan<float> input, Span<float> output, int rows)
    {
        context.WithTensorBytes(norm.Weight, 0, HiddenSize * sizeof(float), static (gamma, s) =>
        {
            s.Gamma = MemoryMarshal.Cast<byte, float>(gamma);
            s.Context.WithTensorBytes(s.Bias, 0, HiddenSize * sizeof(float), static (beta, inner) =>
                TransformerKernels.LayerNorm(inner.Input, inner.Gamma, MemoryMarshal.Cast<byte, float>(beta),
                    inner.Output, inner.Rows, HiddenSize, 1e-5f, inner.Token), s);
        }, new NormState(context, norm.Bias, rows, input, output, ct));
    }

    internal ref struct NormState(InferenceContext context, int bias, int rows, ReadOnlySpan<float> input,
        Span<float> output, CancellationToken token)
    {
        internal readonly InferenceContext Context = context;
        internal readonly int Bias = bias, Rows = rows;
        internal ReadOnlySpan<float> Gamma;
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output;
        internal readonly CancellationToken Token = token;
    }
}
