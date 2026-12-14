using System.Numerics;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    private sealed record AffineSwish(int End, float Scale, float Shift, float Alpha, float Beta,
        float OutputScale, float OutputShift);
    private AffineSwish?[]? _swish;

    // Match scalar affine transforms either side of HardSwish. Identity aliases
    // can be crossed only when every omitted assignment is private to this chain.
    private void TryFuseSwish(int start)
    {
        var first = code[start];
        if (first.Op != Op.Mul || Constant(first.Inputs[0]).Length != 1) return;
        var input = first.Inputs[1];
        int i = start;
        bool Next(Op op, int argument, int uses = 1)
        {
            while (++i < code.Length)
            {
                int slot = code[i - 1].Output;
                if (graph.Output == slot) return false;
                var next = code[i];
                if (next.Op == Op.Identity)
                {
                    if (graph.Consumers[slot] != 1 || next.Inputs[0].Slot != slot) return false;
                    continue;
                }
                return next.Op == op && graph.Consumers[slot] == uses && next.Inputs[argument].Slot == slot;
            }
            return false;
        }

        if (!Next(Op.Add, 0)) return;
        var shift = Constant(code[i].Inputs[1]);
        if (shift.Length != 1 || !Next(Op.HardSigmoid, 0, 2)) return;
        var gate = code[i];
        if (i + 1 >= code.Length || code[i + 1].Op != Op.Mul || !Next(Op.Mul, 0) ||
            code[i].Inputs[1].Slot != gate.Inputs[0].Slot || !Next(Op.Mul, 1)) return;
        var outputScale = Constant(code[i].Inputs[0]);
        if (outputScale.Length != 1 || !Next(Op.Add, 0)) return;
        var outputShift = Constant(code[i].Inputs[1]);
        if (outputShift.Length != 1) return;
        int distance = Math.Abs(graph.Offsets[input.Slot] - graph.Offsets[code[i].Output]);
        if (distance != 0 && distance < graph.Tensors[input.Slot].Elements * 4) return;
        (_swish ??= new AffineSwish?[code.Length])[start] = new(i, Constant(first.Inputs[0])[0],
            shift[0], gate.Alpha, gate.Beta, outputScale[0], outputShift[0]);
    }

    private static void Activate(ReadOnlySpan<float> x, Span<float> y, AffineSwish f, CancellationToken ct)
    {
        int j = 0;
        for (; j <= x.Length - Vector<float>.Count; j += Vector<float>.Count)
        {
            if ((j & 2047) == 0) ct.ThrowIfCancellationRequested();
            var v = new Vector<float>(x[j..]) * f.Scale + new Vector<float>(f.Shift);
            var gate = Vector.Clamp(v * f.Alpha + new Vector<float>(f.Beta), Vector<float>.Zero, Vector<float>.One);
            (v * gate * f.OutputScale + new Vector<float>(f.OutputShift)).CopyTo(y[j..]);
        }
        for (; j < x.Length; j++)
        {
            float v = x[j] * f.Scale + f.Shift;
            y[j] = v * Math.Clamp(v * f.Alpha + f.Beta, 0, 1) * f.OutputScale + f.OutputShift;
        }
    }
}
