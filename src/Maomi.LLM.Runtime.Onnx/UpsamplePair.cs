using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    // Both 2x2 stride-two projections write nonoverlapping tiles. Consume
    // their intermediate feature map locally, including its bias and ReLU.
    private bool IsUpsamplePair(int i, ReadOnlySpan<float> input, float[] arena)
    {
        var first = code[i];
        var last = code[i + 3];
        if (first.Shape[1] > 64 || first.Inputs[0].Shape[1] > 128 ||
            code[i + 1].Op != Op.Add || code[i + 2].Op != Op.Relu ||
            last.Op != Op.ConvTranspose || last.Shape[1] != 1 || code[i + 4].Op != Op.Add ||
            !FixedWeights(first) || !FixedWeights(last)) return false;
        for (int j = i; j < i + 4; j++)
        {
            int slot = code[j].Output;
            if (graph.Consumers[slot] != 1 || graph.Output == slot || code[j + 1].Inputs[0].Slot != slot)
                return false;
        }
        var bias = code[i + 1].Inputs[1];
        int target = code[i + 4].Output;
        return bias.Shape is [1, var channels, 1, 1] && channels == first.Shape[1] &&
            Constant(bias).Length == channels && Constant(code[i + 4].Inputs[1]).Length == 1 &&
            !input.Overlaps(arena.AsSpan(graph.Offsets[target] / 4, graph.Tensors[target].Elements));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void UpsamplePair(float[] arena, int index, int start, int end, CancellationToken ct)
    {
        var first = code[index];
        var x = Read(arena, first.Inputs[0]);
        var shape = first.Inputs[0].Shape;
        int inputs = shape[1], width = shape[3], plane = shape[2] * width;
        int hidden = first.Shape[1], stride = width * 4;
        var w = Constant(first.Inputs[1]);
        var bias = Constant(code[index + 1].Inputs[1]);
        var projection = Constant(code[index + 3].Inputs[1]);
        var shift = Vector256.Create(Constant(code[index + 4].Inputs[1])[0]);
        var y = arena.AsSpan(graph.Offsets[code[index + 4].Output] / 4, 16 * plane);
        Span<float> pixels = stackalloc float[32];
        Span<Vector256<float>> block = stackalloc Vector256<float>[16];
        for (int row = start; row < end; row++)
        for (int col = 0; col < width; col += 8)
        {
            ct.ThrowIfCancellationRequested();
            block.Clear();
            for (int o = 0; o < hidden; o++)
            {
                var a = Vector256<float>.Zero;
                var b = a;
                var c = a;
                var d = a;
                for (int i = 0; i < inputs; i++)
                {
                    var v = Vector256.Create(x.Slice(i * plane + row * width + col, 8));
                    int j = (i * hidden + o) * 4;
                    a += v * w[j];
                    b += v * w[j + 1];
                    c += v * w[j + 2];
                    d += v * w[j + 3];
                }
                var offset = Vector256.Create(bias[o]);
                a = Positive(a + offset);
                b = Positive(b + offset);
                c = Positive(c + offset);
                d = Positive(d + offset);
                for (int k = 0; k < 4; k++)
                {
                    var weight = Vector256.Create(projection[4 * o + k]);
                    block[k] += a * weight;
                    block[k + 4] += b * weight;
                    block[k + 8] += c * weight;
                    block[k + 12] += d * weight;
                }
            }
            int dest = row * 4 * stride + 4 * col;
            for (int k = 0; k < 4; k++)
            {
                int j = (k / 2) * 8 + (k % 2) * 2;
                Interleave(block[j] + shift, block[j + 4] + shift, pixels);
                Interleave(block[j + 1] + shift, block[j + 5] + shift, pixels[16..]);
                Interleave(Vector256.Create(pixels[..8]), Vector256.Create(pixels[16..24]), y[dest..]);
                Interleave(Vector256.Create(pixels[8..16]), Vector256.Create(pixels[24..]), y[(dest + 16)..]);
                dest += stride;
            }
        }
    }
}
