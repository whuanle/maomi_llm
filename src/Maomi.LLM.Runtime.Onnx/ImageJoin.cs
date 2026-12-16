namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    // Write independent branches directly into the joined channel planes.
    // Match a pooled branch with an activated branch, or a feature pyramid
    // whose last input already has the requested resolution.
    private int? MatchJoin(int i, int count, float[] arena)
    {
        bool pool = code[i].Op == Op.Relu;
        int end = i + (pool ? 2 : 3);
        if (end >= count) return null;
        var join = code[end];
        if (join.Op != Op.Concat || join.Axis != 1 || join.Shape is not [1, _, _, _] ||
            join.Inputs.Length != (pool ? 2 : 4) || graph.Tensors[join.Output].Elements < 128 * 1024)
            return null;
        var dst = arena.AsSpan(graph.Offsets[join.Output] / 4, graph.Tensors[join.Output].Elements);
        for (int j = i; j < end; j++)
        {
            var branch = code[j];
            if (pool && j == i + 1)
            {
                if (branch.Op != Op.MaxPool || branch.Kernel is not [2, 2] ||
                    branch.Strides is not [1, 1] || branch.Pads is not [0, 0, 1, 1]) return null;
            }
            else if (!pool && branch.Op != Op.Resize) return null;
            if (join.Inputs[pool ? end - j - 1 : j - i].Slot != branch.Output ||
                graph.Consumers[branch.Output] != 1 || graph.Output == branch.Output ||
                Read(arena, branch.Inputs[0]).Overlaps(dst)) return null;
        }
        return end;
    }

    private void JoinPlanes(int index, float[] arena, int first, int end, CancellationToken ct)
    {
        var join = code[index];
        int h = join.Shape[2], w = join.Shape[3], area = h * w;
        var y = arena.AsSpan(graph.Offsets[join.Output] / 4, graph.Tensors[join.Output].Elements);
        bool pool = join.Inputs.Length == 2;
        int offset = 0;
        for (int j = 0; j < join.Inputs.Length && offset < end; j++)
        {
            var input = join.Inputs[j];
            int left = Math.Max(offset, first);
            int start = left - offset;
            offset += input.Shape[1];
            int count = Math.Min(offset, end) - left;
            if (count <= 0) continue;
            ct.ThrowIfCancellationRequested();
            var dst = y.Slice(left * area, count * area);
            if (!pool && j == 3)
            {
                Read(arena, input).Slice(start * area, count * area).CopyTo(dst);
                continue;
            }
            var branch = code[pool ? index - j - 1 : index - 3 + j];
            var src = branch.Inputs[0];
            int plane = src.Shape[2] * src.Shape[3];
            var x = Read(arena, src).Slice(start * plane, count * plane);
            if (branch.Op == Op.Relu) Relu(x, dst, ct);
            else if (branch.Op == Op.MaxPool) MaxPool2x2(x, dst, h, w, ct);
            else Upsample(x, dst, w, branch.Axis, ct);
        }
    }
}
