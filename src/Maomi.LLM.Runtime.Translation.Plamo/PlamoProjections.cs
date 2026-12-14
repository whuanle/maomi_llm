using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Kernels.Scalar;
using System.Runtime.InteropServices;
using static Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoProfile;

namespace Maomi.LLM.Runtime.Models.Translation.Plamo;

internal readonly ref partial struct PlamoModel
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
            if (Bf16Projection.TryProject(s.Kernels, bytes, s.Input, s.Output, s.Rows, segmented: true, s.Token)) return;
            if (MappedLinear.TryBFloat16(s.Kernels, bytes, s.Input, s.Output, s.Rows, segmented: true, s.Token)) return;
            // Bound both the decoded tile and reduction chain. The Core F32 GEMM handles
            // each 256-wide K fragment; double reduction of those F32 partials prevents
            // long 6144-wide accumulation from magnifying otherwise small upstream error.
            const int tileColumns = 32, reductionWidth = 256;
            var decoded = s.Tile[..(tileColumns * s.Width)];
            var partial = s.Tile.Slice(tileColumns * s.Width, s.Rows * tileColumns);
            var sums = MemoryMarshal.Cast<float,double>(s.Tile.Slice(tileColumns * s.Width + s.Rows * tileColumns, s.Rows * tileColumns * 2));
            for (int at = 0; at < s.Columns; at += tileColumns)
            {
                int count = Math.Min(tileColumns, s.Columns-at); s.Token.ThrowIfCancellationRequested();
                var block = decoded[..(count * s.Width)];
                BFloat16Kernels.Decode(bytes.Slice(at * s.Width * 2, block.Length * 2), block, s.Token);
                sums.Clear();
                for (int k = 0; k < s.Width; k += reductionWidth)
                {
                    int n = Math.Min(reductionWidth,s.Width-k);
                    s.Kernels.Gemm(new ReadOnlyMatrixView(block[k..],count,n,s.Width),new(s.Input[k..],s.Rows,n,s.Width),
                        new(partial,s.Rows,count,tileColumns),s.Token);
                    for (int row=0;row<s.Rows;row++) for(int col=0;col<count;col++)
                        sums[row*tileColumns+col] += partial[row*tileColumns+col];
                }
                for(int row=0;row<s.Rows;row++) for(int col=0;col<count;col++)
                    s.Output[row*s.Columns+at+col]=(float)sums[row*tileColumns+col];
            }
        },
            new ProjectionState(kernels, rows, width, columns, input, output, buffers.Tile, ct, parallel));
    }
    private void Normalize(int slot, ReadOnlySpan<float> input, Span<float> output, int width, float offset)
    {
        context.WithTensorBytes(slot, 0, width * (quant is null ? 2 : 4), static (bytes, s) =>
        {
            Span<float> gamma = stackalloc float[HiddenSize]; gamma = gamma[..s.Width];
            if (bytes.Length == s.Width * sizeof(float)) MemoryMarshal.Cast<byte, float>(bytes).CopyTo(gamma);
            else CpuWeightTiles.DecodeBFloat16(s.Cpu, bytes, gamma, s.Token);
            for (int d = 0; d < s.Width; d++) gamma[d] += s.Offset;
            for (int row = 0; row < s.Input.Length / s.Width; row++)
            {
                s.Token.ThrowIfCancellationRequested();
                var x = s.Input.Slice(row * s.Width, s.Width); var y = s.Output.Slice(row * s.Width, s.Width);
                double sum = 0;
                for (int d = 0; d < s.Width; d++) sum += (double)x[d] * x[d];
                float inverse = 1f / MathF.Sqrt((float)(sum / s.Width) + 1e-6f);
                TranslationActivations.Scale(s.Cpu, x, inverse, gamma, y);
            }
        }, new NormState(kernels, input, output, width, offset, ct));
    }
    private void Rotate(Span<float> values, int rows, int heads, int past, bool global)
    {
        var cosTable = constants.Position(global ? "maomi.rope.global.cos" : "maomi.rope.local.cos");
        var sinTable = constants.Position(global ? "maomi.rope.global.sin" : "maomi.rope.local.sin");
        // Global frozen tables already contain YaRN concentration on both Q and K.
        for (int row = 0; row < rows; row++)
        {
            ct.ThrowIfCancellationRequested();
            var cos = cosTable.Slice((past + row) * HeadWidth, HeadWidth);
            var sin = sinTable.Slice((past + row) * HeadWidth, HeadWidth);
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
        internal readonly Span<float> Output = output; internal readonly CancellationToken Token = token;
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
    internal readonly ref struct NormState(CpuKernelDispatch cpu, ReadOnlySpan<float> input, Span<float> output, int width, float offset, CancellationToken token)
    {
        internal readonly CpuKernelDispatch Cpu = cpu;
        internal readonly ReadOnlySpan<float> Input = input; internal readonly Span<float> Output = output;
        internal readonly int Width = width; internal readonly float Offset = offset; internal readonly CancellationToken Token = token;
    }
}

