using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    internal sealed record Projection(int Start, int Offset, int Peak, int TileRows, Value Input, Value Weights, Value Bias);

    // Walk backwards across storage-only views. A reshape may change leading
    // dimensions, but each final Softmax row must still cover one projection row.
    internal Projection? MatchProjection(CpuKernelDispatch cpu)
    {
        var end = code[^1];
        if (end.Op != Op.Softmax || end.Output != graph.Output || end.Axis != end.Shape.Length - 1)
            throw new NotSupportedException("Top1 requires a terminal last-axis Softmax.");
        if (!cpu.UsesFp32Fma || end.Shape[^1] < 1024) return null;
        int i = code.Length - 2;
        int slot = end.Inputs[0].Slot;
        bool Owns(int index, int value) => index >= 0 && code[index].Output == value && graph.Consumers[value] == 1;
        while (Owns(i, slot) && graph.Steps[i].IsView) slot = code[i--].Inputs[0].Slot;
        if (!Owns(i, slot)) return null;
        Value bias;
        if (code[i].Op == Op.Add && i > 0 && _linear?[i - 1] == true)
        {
            bias = code[i].Inputs[1];
            i--;
        }
        else if (code[i] is { Op: Op.Gemm, TransA: false, TransB: false, Alpha: 1, Beta: 1, Inputs.Length: 3 })
            bias = code[i].Inputs[2];
        else return null;

        var n = code[i];
        int width = end.Shape[^1];
        var w = n.Inputs[1];
        if (w.Shape is not [_, var columns] || columns != width || bias.Shape is not [var size] ||
            size != width || constants[w.Slot].IsEmpty || constants[bias.Slot].IsEmpty ||
            n.Shape[^2] < PackedLinear.FastTileRows) return null;

        // The original projection slot cannot alias its input. Retain only the
        // first tile and every preceding buffer, including the graph input.
        int offset = graph.Offsets[n.Output] / sizeof(float);
        int peak = checked(offset + PackedLinear.FastTileRows * width);
        foreach (var b in graph.Plan.Buffers)
            if (b.Lifetime.FirstOperation < i || i == 0 && b.Offset == graph.Offsets[0])
                peak = Math.Max(peak, (b.Offset + b.Lifetime.ByteLength) / sizeof(float));
        // Reuse idle prefix storage to process multiple eight-row blocks per
        // pass over the packed weights, without increasing the arena size.
        int blocks = Math.Min(3, (peak - offset) / width / PackedLinear.FastTileRows);
        return new(i, offset, peak, blocks * PackedLinear.FastTileRows, n.Inputs[0], w, bias);
    }

    internal PackedLinear Pack(Projection p, CancellationToken ct) =>
        PackedLinear.Pack(Constant(p.Weights), p.Weights.Shape[0], p.Weights.Shape[1], ct);

    internal void ExecuteTop1(CpuKernelDispatch cpu, float[] arena, Projection? projection,
        PackedLinear? packed, Span<int> indices, Span<float> scores, bool skipBlank, CancellationToken ct, ImageWork? work)
    {
        int width = code[^1].Shape[^1];
        if (projection is not { } p)
        {
            Execute(cpu, arena, ct, work: work);
            var output = arena.AsSpan(graph.Offsets[graph.Output] / sizeof(float), indices.Length * width);
            for (int row = 0; row < indices.Length; row++)
            {
                ct.ThrowIfCancellationRequested();
                var values = output.Slice(row * width, width);
                int best = 0;
                for (int j = 1; j < width; j++)
                {
                    if ((j & 2047) == 0) ct.ThrowIfCancellationRequested();
                    if (values[j] > values[best]) best = j;
                }
                indices[row] = best;
                scores[row] = skipBlank && best == 0 ? 0 : values[best];
            }
            return;
        }

        Execute(cpu, arena, ct, p.Start, work);
        int inner = p.Weights.Shape[0];
        var input = Read(arena, p.Input);
        var bias = Constant(p.Bias);
        if (packed != null)
        {
            try
            {
                packed.Top1(cpu, input, bias,
                    arena.AsSpan(p.Offset, packed.PreferredScratchElements(cpu)),
                    indices, scores, ct, skipBlank);
            }
            catch (InvalidDataException error)
            {
                throw new ArgumentException("Non-finite Top1 input.", error);
            }
            return;
        }
        for (int first = 0; first < indices.Length; first += p.TileRows)
        {
            int rows = Math.Min(p.TileRows, indices.Length - first);
            var batch = input.Slice(first * inner, rows * inner);
            var tile = arena.AsSpan(p.Offset, rows * width);
            cpu.Linear(batch, Constant(p.Weights), bias, tile, rows, inner, width, ct);
            OutputSoftmax(tile, tile, width, ct, indices.Slice(first, rows), scores.Slice(first, rows), skipBlank);
        }
    }
}
