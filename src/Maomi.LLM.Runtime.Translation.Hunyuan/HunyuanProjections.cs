using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;
using static Maomi.LLM.Runtime.Models.Translation.Hunyuan.HunyuanProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Hunyuan;

internal readonly ref partial struct HunyuanModel
{
    private void Embed(scoped ReadOnlySpan<int> ids, Span<float> output)
    {
        for (int row = 0; row < ids.Length; row++)
        {
            if ((uint)ids[row] >= VocabularySize) throw new ArgumentOutOfRangeException(nameof(ids));
            if (quant is not null)
            {
                quant[weights.Embedding].Embed(context, weights.Embedding, ids[row], output.Slice(row * HiddenSize, HiddenSize), ct);
                continue;
            }
            context.WithTensorBytes(weights.Embedding, (long)ids[row] * HiddenSize * 2, HiddenSize * 2,
                static (bytes, state) => CpuWeightTiles.DecodeBFloat16(state.Cpu, bytes, state.Output, state.Token),
                new DecodeState(kernels, output.Slice(row * HiddenSize, HiddenSize), ct));
        }
    }

    private void Project(int slot, ReadOnlySpan<float> input, Span<float> output, int rows)
    {
        if (quant is not null)
        {
            quant[slot].Project(context, slot, input, output, rows, ct);
            return;
        }
        int width = input.Length / rows, columns = output.Length / rows;
        context.WithTensorBytes(slot, 0, checked(width * columns * 2), static (bytes, s) =>
        {
            if (s.Parallel?.TryProject(bytes, s.Input, s.Output, s.Rows, s.Token) == true) return;
            if (Bf16Projection.TryProject(s.Kernels, bytes, s.Input, s.Output, s.Rows, segmented: false, s.Token)) return;
            if (MappedLinear.TryBFloat16(s.Kernels, bytes, s.Input, s.Output, s.Rows, segmented: false, s.Token)) return;
            BFloat16Kernels.Gemm(s.Kernels, bytes, new(s.Input, s.Rows, s.Width, s.Width),
                new(s.Output, s.Rows, s.Columns, s.Columns), s.Tile, s.Token);
        },
            new ProjectionState(kernels, rows, width, columns, input, output, buffers.Tile, ct, parallel));
    }

    // Direct gamma, not the 1+gamma convention used by some other families.
    // Each per-head norm uses the same learned 128-element vector.
    private void Normalize(int slot, ReadOnlySpan<float> input, Span<float> output, int width)
    {
        context.WithTensorBytes(slot, 0, width * (quant is null ? 2 : 4), static (bytes, s) =>
        {
            Span<float> gamma = stackalloc float[HiddenSize];
            gamma = gamma[..s.Width];
            if (bytes.Length == s.Width * sizeof(float)) MemoryMarshal.Cast<byte, float>(bytes).CopyTo(gamma);
            else CpuWeightTiles.DecodeBFloat16(s.Cpu, bytes, gamma, s.Token);
            for (int row = 0; row < s.Input.Length / s.Width; row++)
            {
                s.Token.ThrowIfCancellationRequested();
                var x = s.Input.Slice(row * s.Width, s.Width);
                var y = s.Output.Slice(row * s.Width, s.Width);
                double sum = 0;
                for (int d = 0; d < s.Width; d++) sum += (double)x[d] * x[d];
                float inverse = 1f / MathF.Sqrt((float)(sum / s.Width) + 1e-5f);
                TranslationActivations.Scale(s.Cpu, x, inverse, gamma, y);
            }
        }, new NormState(kernels, input, output, width, ct));
    }

    private void Rotate(Span<float> values, int rows, int heads, int past)
    {
        for (int row = 0; row < rows; row++)
        {
            ct.ThrowIfCancellationRequested();
            var cos = constants.Cos.Slice((past + row) * HeadWidth, HeadWidth);
            var sin = constants.Sin.Slice((past + row) * HeadWidth, HeadWidth);
            for (int h = 0; h < heads; h++)
            {
                var head = values.Slice((row * heads + h) * HeadWidth, HeadWidth);
                for (int d = 0; d < HeadWidth / 2; d++)
                {
                    float a = head[d], b = head[d + HeadWidth / 2];
                    head[d] = a * cos[d] - b * sin[d];
                    head[d + HeadWidth / 2] = b * cos[d + HeadWidth / 2] + a * sin[d + HeadWidth / 2];
                }
            }
        }
    }

    internal readonly ref struct DecodeState(CpuKernelDispatch cpu, Span<float> output, CancellationToken token)
    {
        internal readonly CpuKernelDispatch Cpu = cpu;
        internal readonly Span<float> Output = output;
        internal readonly CancellationToken Token = token;
    }
    internal readonly ref struct ProjectionState(CpuKernelDispatch kernels, int rows, int width, int columns,
        ReadOnlySpan<float> input, Span<float> output, Span<float> tile, CancellationToken token, Bf16ParallelProjection? parallel)
    {
        internal readonly Bf16ParallelProjection? Parallel = parallel;
        internal readonly CpuKernelDispatch Kernels = kernels;
        internal readonly int Rows = rows, Width = width, Columns = columns;
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output, Tile = tile;
        internal readonly CancellationToken Token = token;
    }
    internal readonly ref struct NormState(CpuKernelDispatch cpu, ReadOnlySpan<float> input, Span<float> output, int width, CancellationToken token)
    {
        internal readonly CpuKernelDispatch Cpu = cpu;
        internal readonly ReadOnlySpan<float> Input = input;
        internal readonly Span<float> Output = output;
        internal readonly int Width = width;
        internal readonly CancellationToken Token = token;
    }
}
