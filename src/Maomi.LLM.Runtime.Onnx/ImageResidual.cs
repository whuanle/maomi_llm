using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    // Match x + x * channelScale and x + nearest2x(lowResolution).
    // The intermediate has a single use. Its input may have expired by Add.
    private bool CanFuseResidual(int i, float[] arena)
    {
        var n = code[i];
        var add = code[i + 1];
        if (n.Shape is not [1, var channels, _, _] || graph.Tensors[n.Output].Elements < 32768 ||
            graph.Consumers[n.Output] != 1 || graph.Output == n.Output || add.Op != Op.Add ||
            add.Inputs[1].Slot != n.Output || !add.Inputs[0].Shape.AsSpan().SequenceEqual(n.Shape)) return false;

        var dst = arena.AsSpan(graph.Offsets[add.Output] / 4, graph.Tensors[add.Output].Elements);
        if (n.Op == Op.Resize)
            return n.Axis == 2 && n.Shape[3] % 16 == 0 && !Read(arena, n.Inputs[0]).Overlaps(dst);
        return n.Inputs[0].Slot == add.Inputs[0].Slot && n.Inputs[1].Shape is [1, var c, 1, 1] &&
            c == channels && !Read(arena, n.Inputs[1]).Overlaps(dst);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void Residual(int index, float[] arena, int start, int end, CancellationToken ct)
    {
        var n = code[index];
        var add = code[index + 1];
        var x = Read(arena, add.Inputs[0]);
        var src = Read(arena, n.Inputs[n.Op == Op.Mul ? 1 : 0]);
        var y = arena.AsSpan(graph.Offsets[add.Output] / 4, x.Length);
        int width = n.Shape[3], plane = n.Shape[2] * width;
        if (n.Op == Op.Mul)
        {
            for (int channel = start; channel < end; channel++)
            {
                var scale = Vector256.Create(src[channel]);
                int j = channel * plane, stop = j + plane;
                ct.ThrowIfCancellationRequested();
                for (; j <= stop - 8; j += 8)
                {
                    if ((j & 4095) < 8) ct.ThrowIfCancellationRequested();
                    var v = Vector256.Create(x.Slice(j, 8));
                    (v + v * scale).CopyTo(y[j..]);
                }
                for (; j < stop; j++) y[j] = x[j] + x[j] * src[channel];
            }
            return;
        }

        for (int row = start * plane; row < end * plane; row += 2 * width)
        for (int j = 0; j < width; j += 16)
        {
            if ((j & 4095) == 0) ct.ThrowIfCancellationRequested();
            var v = Vector256.Create(src.Slice(row / 4 + j / 2, 8));
            var a = Avx.UnpackLow(v, v);
            var b = Avx.UnpackHigh(v, v);
            var left = Avx.Permute2x128(a, b, 0x20);
            var right = Avx.Permute2x128(a, b, 0x31);
            int p = row + j;
            (Vector256.Create(x.Slice(p, 8)) + left).CopyTo(y[p..]);
            (Vector256.Create(x.Slice(p + 8, 8)) + right).CopyTo(y[(p + 8)..]);
            p += width;
            (Vector256.Create(x.Slice(p, 8)) + left).CopyTo(y[p..]);
            (Vector256.Create(x.Slice(p + 8, 8)) + right).CopyTo(y[(p + 8)..]);
        }
    }
}
