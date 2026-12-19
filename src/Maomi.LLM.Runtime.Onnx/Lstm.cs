namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    private static void Lstm(Instruction n, ReadOnlySpan<float> input, ReadOnlySpan<float> weights,
        ReadOnlySpan<float> recurrent, ReadOnlySpan<float> bias, ReadOnlySpan<float> initialH,
        ReadOnlySpan<float> initialC, Span<float> output, CancellationToken ct)
    {
        int sequence = n.Inputs[0].Shape[0], batch = n.Inputs[0].Shape[1], width = n.Inputs[0].Shape[2];
        int hidden = n.HiddenSize, directions = n.Direction == 2 ? 2 : 1;
        int gateWidth = 4 * hidden;
        int workspaceLength = checked(6 * hidden);
        Span<float> workspace = stackalloc float[workspaceLength];
        var gates = workspace[..gateWidth];
        var h = workspace.Slice(gateWidth, hidden);
        var c = workspace.Slice(gateWidth + hidden, hidden);
        for (int direction = 0; direction < directions; direction++)
        for (int sample = 0; sample < batch; sample++)
        {
            int initial = (direction * batch + sample) * hidden;
            if (initialH.IsEmpty) h.Clear(); else initialH.Slice(initial, hidden).CopyTo(h);
            if (initialC.IsEmpty) c.Clear(); else initialC.Slice(initial, hidden).CopyTo(c);
            bool reverse = n.Direction == 1 || n.Direction == 2 && direction == 1;
            int weightBase = direction * gateWidth * width;
            int recurrentBase = direction * gateWidth * hidden;
            for (int step = 0; step < sequence; step++)
            {
                ct.ThrowIfCancellationRequested();
                int time = reverse ? sequence - step - 1 : step;
                var x = input.Slice((time * batch + sample) * width, width);
                for (int gate = 0; gate < gateWidth; gate++)
                {
                    float value = bias.IsEmpty ? 0 :
                        bias[direction * 8 * hidden + gate] +
                        bias[direction * 8 * hidden + gateWidth + gate];
                    var w = weights.Slice(weightBase + gate * width, width);
                    var r = recurrent.Slice(recurrentBase + gate * hidden, hidden);
                    for (int i = 0; i < width; i++) value += x[i] * w[i];
                    for (int i = 0; i < hidden; i++) value += h[i] * r[i];
                    gates[gate] = gate / hidden == 3 ? MathF.Tanh(value) : Sigmoid(value);
                }
                for (int i = 0; i < hidden; i++)
                {
                    c[i] = gates[2 * hidden + i] * c[i] + gates[i] * gates[3 * hidden + i];
                    h[i] = gates[hidden + i] * MathF.Tanh(c[i]);
                }
                int target = ((time * directions + direction) * batch + sample) * hidden;
                h.CopyTo(output.Slice(target, hidden));
            }
        }
    }

    private static float Sigmoid(float value) => value >= 0
        ? 1 / (1 + MathF.Exp(-value))
        : MathF.Exp(value) / (1 + MathF.Exp(value));
}
