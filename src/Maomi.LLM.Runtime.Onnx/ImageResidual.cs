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
        if (n.Op == Op.Mul) ScaleResidual(x, src, y, start, end, plane, ct);
        else ResizeResidual(x, src, y, start, end, plane, width, ct);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ScaleResidual(ReadOnlySpan<float> x, ReadOnlySpan<float> src, Span<float> y,
        int start, int end, int plane, CancellationToken ct)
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
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ResizeResidual(ReadOnlySpan<float> x, ReadOnlySpan<float> src, Span<float> y,
        int start, int end, int plane, int width, CancellationToken ct)
    {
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

    // Two residuals share the same full-resolution activation. Each worker
    // reads and overwrites only its own channels. No later instruction other
    // than the bound consumer may observe the new address.
    internal void BindInPlaceResiduals(int scale, int resize, int consumer)
    {
        if (_ranges?[consumer] is not { } next || graph.Steps.Any(s => s.IsView)) return;
        var mul = code[scale];
        var up = code[resize];
        var first = code[scale + 1];
        var second = code[resize + 1];
        int x = mul.Inputs[0].Slot;
        if (mul.Op != Op.Mul || up.Op != Op.Resize || up.Axis != 2 ||
            mul.Shape is not [1, int channels, int height, int width] || width % 16 != 0 ||
            mul.Inputs[1].Shape is not [1, var c, 1, 1] || c != channels ||
            !up.Shape.AsSpan().SequenceEqual(mul.Shape) ||
            !Matches(first, x, mul.Output) || !Matches(second, first.Output, up.Output) ||
            graph.Consumers[first.Output] != 1 || graph.Consumers[second.Output] != 1 ||
            code[consumer].Inputs[0].Slot != second.Output) return;

        int offset = graph.Offsets[x];
        int length = graph.Tensors[x].Elements;
        int end = offset + length * sizeof(float);
        foreach (var buffer in graph.Plan.Buffers)
        {
            var life = buffer.Lifetime;
            if (life.Name == graph.Tensors[x].Name)
            {
                if (life.LastOperation != scale + 1) return;
                continue;
            }
            // The two intermediate planes and their adds will no longer be materialized.
            if (life.FirstOperation == scale || life.FirstOperation == scale + 1 ||
                life.FirstOperation == resize || life.FirstOperation == resize + 1) continue;
            if (life.FirstOperation <= consumer && life.LastOperation >= scale &&
                buffer.Offset < end && offset < buffer.Offset + life.ByteLength) return;
        }

        int gain = graph.Offsets[mul.Inputs[1].Slot];
        int low = graph.Offsets[up.Inputs[0].Slot];
        if (offset < 0 || gain < 0 || low < 0 || height % 2 != 0 ||
            !up.Inputs[0].Shape.AsSpan().SequenceEqual([1, channels, height / 2, width / 2])) return;
        _ranges[scale] = new(gain / 4, channels, offset / 4, length, scale + 1, channels,
            (src, y, start, stop, ct) => ScaleResidual(y, src, y, start, stop, height * width, ct));
        _ranges[resize] = new(low / 4, length / 4, offset / 4, length, resize + 1, channels,
            (src, y, start, stop, ct) => ResizeResidual(y, src, y, start, stop, height * width, width, ct));
        _ranges[consumer] = next.WithInput(offset / 4);

        bool Matches(Instruction add, int left, int right) =>
            add.Op == Op.Add && add.Inputs[0].Slot == left && add.Inputs[1].Slot == right &&
            add.Inputs[0].Shape.AsSpan().SequenceEqual(mul.Shape) &&
            graph.Consumers[right] == 1 && graph.Output != right && graph.Output != add.Output;
    }
}
