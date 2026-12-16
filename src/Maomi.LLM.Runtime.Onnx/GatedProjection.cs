using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    // Conv -> (x * (erf(x / divisor) + shift)) -> scale -> Conv.
    // The existing gate matcher verifies the intermediate edges and constants.
    private bool IsGatedPair(int i, Instruction first)
    {
        if (_gates?[i + 1] is not { } gate || code[i + 1].Op != Op.Div ||
            code[i + 1].Inputs[0].Slot != first.Output || graph.Consumers[first.Output] != 2 ||
            first.Output == graph.Output || first.Inputs[0].Shape[1] > 384 || first.Shape[1] > 768 ||
            first.Shape[1] > 128 && first.Shape[1] % 96 != 0)
            return false;

        var product = code[gate.End];
        var scale = code[i + 5];
        var last = code[i + 6];
        if (scale.Op != Op.Mul || scale.Inputs[0].Slot != product.Output || Constant(scale.Inputs[1]).Length != 1 ||
            last.Op != Op.Conv || last.Inputs[0].Slot != scale.Output || Classify(last) != Partition.PixelTiles ||
            graph.Consumers[product.Output] != 1 || graph.Consumers[scale.Output] != 1 ||
            graph.Output == product.Output || graph.Output == scale.Output ||
            !FixedWeights(first) || !FixedWeights(last)) return false;

        // A single hidden block reads every input channel before storing.
        // Multiple blocks reread the input, so their output must be disjoint.
        int x = first.Inputs[0].Slot, y = last.Output;
        long start = graph.Offsets[x], dest = graph.Offsets[y];
        return start < 0 || (dest == start && first.Shape[1] <= 128) || dest >= start + graph.Tensors[x].Elements * 4L ||
            start >= dest + graph.Tensors[y].Elements * 4L;
    }

    private bool FixedWeights(Instruction n) => !constants[n.Inputs[1].Slot].IsEmpty &&
        (n.Inputs.Length == 2 || !constants[n.Inputs[2].Slot].IsEmpty);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void GatedPair(CpuKernelDispatch cpu, float[] arena, int index, int start, int end, CancellationToken ct)
    {
        var first = code[index];
        var last = code[index + 6];
        var gate = _gates![index + 1]!;
        var scale = Vector256.Create(Constant(code[index + 5].Inputs[1])[0]);
        var x = Read(arena, first.Inputs[0]);
        var w1 = Constant(first.Inputs[1]);
        var b1 = first.Inputs.Length == 3 ? Constant(first.Inputs[2]) : default;
        var w2 = Constant(last.Inputs[1]);
        var b2 = last.Inputs.Length == 3 ? Constant(last.Inputs[2]) : default;
        var y = arena.AsSpan(graph.Offsets[last.Output] / 4, graph.Tensors[last.Output].Elements);
        int inputs = first.Inputs[0].Shape[1], hidden = first.Shape[1], plane = first.Shape[2] * first.Shape[3];
        // Larger projections reuse the same two bounded tiles across input
        // and hidden blocks, keeping the original multiply-add order.
        int hiddenBlock = hidden <= 128 ? hidden : 96;
        int inputBlock = Math.Min(192, inputs);
        Span<Vector256<float>> tile = stackalloc Vector256<float>[2 * Math.Max(inputBlock, hiddenBlock)];
        Span<float> temp = stackalloc float[16 * hiddenBlock];
        for (int t = start; t < end; t++)
        for (int h = 0; h < hidden; h += hiddenBlock)
        {
            int pixel = t * 16;
            int rows = hiddenBlock;
            var weights = w1.Slice(h * inputs, rows * inputs);
            var bias = b1.IsEmpty ? default : b1.Slice(h, rows);
            for (int c = 0; c < inputs; c += inputBlock)
            {
                int count = Math.Min(inputs - c, inputBlock);
                for (int j = 0, pos = c * plane + pixel; j < count; j++, pos += plane)
                {
                    tile[2 * j] = Vector256.Create(x.Slice(pos, 8));
                    tile[2 * j + 1] = Vector256.Create(x.Slice(pos + 8, 8));
                }
                Accumulate(tile[..(2 * count)], weights, bias, temp, rows, inputs, c, 16, 0, ct);
            }
            var activation = tile[..(2 * rows)];
            cpu.ErfGate(temp[..(16 * rows)], MemoryMarshal.Cast<Vector256<float>, float>(activation), gate.Scale, gate.Shift, ct);
            for (int j = 0; j < activation.Length; j++) activation[j] *= scale;
            Accumulate(activation, w2, b2, y, last.Shape[1], hidden, h, plane, pixel, ct);
        }
    }
}
