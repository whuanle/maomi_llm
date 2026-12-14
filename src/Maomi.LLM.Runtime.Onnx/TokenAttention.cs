using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Maomi.LLM.Runtime.Execution;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class Compiler
{
    // Match already validated, concrete shapes before Core assigns arena offsets.
    // Only consume a private chain. A view or an exported score also counts as a use.
    private void FuseTokenAttention(int output)
    {
        var uses = new int[_slots.Count];
        uses[output]++;
        foreach (var step in _steps)
            foreach (var slot in step.Inputs) uses[slot]++;

        for (int i = 0; i + 3 < _code.Count; i++)
        {
            var scores = _code[i];
            if (scores.Op != Op.MatMul ||
                scores.Inputs[0].Shape is not [var batch, var heads, var length, var width] ||
                length is < 128 or > 8192 || length % 16 != 0 || width > 8192 || width % 16 != 0 ||
                !scores.Inputs[1].Shape.AsSpan().SequenceEqual([batch, heads, width, length])) continue;

            int addIndex = i + 1;
            float divisor = 1;
            if (_code[addIndex].Op == Op.Div)
            {
                var scale = _code[addIndex++].Inputs[1];
                if (_weights[scale.Slot].Length != sizeof(float)) continue;
                divisor = MemoryMarshal.Read<float>(_weights[scale.Slot].Span);
                if (!float.IsFinite(divisor) || divisor == 0) continue;
            }
            int end = addIndex + 2;
            if (end >= _code.Count || _code[addIndex].Op != Op.Add ||
                _code[end - 1] is not { Op: Op.Softmax, Axis: 3 } || _code[end].Op != Op.MatMul) continue;
            var mask = _code[addIndex].Inputs[1];
            var context = _code[end];
            var values = context.Inputs[1];
            if (mask.Shape is not [var mb, 1, var rows, var keys] || mb != batch || keys != length ||
                rows != 1 && rows != length || !values.Shape.AsSpan().SequenceEqual(scores.Inputs[0].Shape)) continue;

            int j = i;
            for (; j < end; j++)
                if (uses[_code[j].Output] != 1 || _code[j + 1].Inputs[0].Slot != _code[j].Output) break;
            if (j != end) continue;

            // Preserve SSA slot IDs. The former score slots now alias one small
            // scratch block, live alongside Q, K, V, mask and the final output.
            int[] tile = [12, length];
            var scratch = new Value(tile, scores.Output);
            for (j = i; j < end; j++)
            {
                int slot = _code[j].Output;
                var name = _slots[slot].Name;
                var op = j == i ? Op.AttentionScratch : Op.Identity;
                Value[] inputs = j == i ? scores.Inputs : [scratch];
                _slots[slot] = new GraphTensor(name, tile);
                _code[j] = new(op, inputs) { Output = slot, Shape = tile };
                _steps[j] = new(name, op.ToString(), inputs.Select(v => v.Slot).ToArray(), slot, view: j != i);
                scratch = new(tile, slot);
            }
            Value[] args = [.. scores.Inputs, values, mask, scratch];
            _code[end] = new(Op.TokenAttention, args) { Output = context.Output, Shape = context.Shape, Alpha = divisor };
            _steps[end] = new(_steps[end].Name, nameof(Op.TokenAttention), args.Select(v => v.Slot).ToArray(), context.Output);
            i = end;
        }
    }
}

internal sealed partial class CompiledGraph
{
    private static void TokenAttention(ReadOnlySpan<float> queries, ReadOnlySpan<float> keys,
        ReadOnlySpan<float> values, ReadOnlySpan<float> mask, Span<float> output, Span<float> scratch,
        Instruction n, CancellationToken ct)
    {
        int heads = n.Shape[1], length = n.Shape[2], width = n.Shape[3];
        int plane = length * width, maskRows = n.Inputs[3].Shape[2], block = scratch.Length / length;
        var divisor = Vector256.Create(n.Alpha);
        for (int h = 0; h < output.Length / plane; h++)
        {
            var key = keys.Slice(h * plane, plane);
            var value = values.Slice(h * plane, plane);
            int maskStart = h / heads * maskRows * length;
            for (int first = 0; first < length; first += block)
            {
                ct.ThrowIfCancellationRequested();
                int rows = Math.Min(block, length - first);
                int offset = h * plane + first * width;
                var scores = scratch[..(rows * length)];
                TokenLinear(queries.Slice(offset, rows * width), key, [], scores, width, length, false, ct);
                for (int r = 0; r < rows; r++)
                {
                    var bias = mask.Slice(maskStart + (maskRows == 1 ? 0 : (first + r) * length), length);
                    var row = scores.Slice(r * length, length);
                    MaskedSoftmax(row, bias, divisor, n.Alpha != 1);
                }
                TokenLinear(scores, value, [], output.Slice(offset, rows * width), length, width, false, ct);
            }
        }
    }

    // Both spans have exactly length elements, a multiple of 16, bounded by 8192.
    // Compute the peak while applying the mask. The block is overwritten in place.
    private static void MaskedSoftmax(Span<float> scores, ReadOnlySpan<float> mask,
        Vector256<float> divisor, bool scale)
    {
        ref float row = ref MemoryMarshal.GetReference(scores);
        ref float bias = ref MemoryMarshal.GetReference(mask);
        var maxima = Vector256.Create(float.MinValue);
        var finite = Vector256.Create(float.MaxValue);
        for (nuint i = 0; i < (nuint)scores.Length; i += 8)
        {
            var x = Vector256.LoadUnsafe(ref row, i);
            if (scale) x /= divisor;
            x += Vector256.LoadUnsafe(ref bias, i);
            if (!Vector256.LessThanOrEqualAll(Vector256.Abs(x), finite))
                throw new ArgumentException("Non-finite Softmax input.");
            maxima = Vector256.Max(maxima, x);
            x.StoreUnsafe(ref row, i);
        }
        float max = maxima[0];
        for (int j = 1; j < 8; j++) max = MathF.Max(max, maxima[j]);
        var peak = Vector256.Create(max);
        var sums = Vector256<double>.Zero;
        for (nuint i = 0; i < (nuint)scores.Length; i += 8)
        {
            var v = Vector256.Exp(Vector256.LoadUnsafe(ref row, i) - peak);
            v.StoreUnsafe(ref row, i);
            sums += Vector256.WidenLower(v) + Vector256.WidenUpper(v);
        }
        var inverse = Vector256.Create((float)(1 / Vector256.Sum(sums)));
        for (nuint i = 0; i < (nuint)scores.Length; i += 8)
            (Vector256.LoadUnsafe(ref row, i) * inverse).StoreUnsafe(ref row, i);
    }
}
