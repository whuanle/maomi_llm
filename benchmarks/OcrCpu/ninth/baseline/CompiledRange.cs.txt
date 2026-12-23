namespace Maomi.LLM.Runtime.Onnx;

// A model adapter may replace a closed subgraph before publishing the model.
// Units are independent stripes of the destination, scheduled on the same CPU
// budget as the built-in operators. No session state is kept by the delegate.
internal delegate void RangeKernel(ReadOnlySpan<float> input, Span<float> output,
    int start, int end, CancellationToken ct);

internal sealed class CompiledRange(int input, int inputLength, int output, int outputLength,
    int last, int units, RangeKernel run)
{
    internal int Last => last;
    internal int Units => units;

    internal void Execute(float[] arena, int start, int end, CancellationToken ct) =>
        run(arena.AsSpan(input, inputLength), arena.AsSpan(output, outputLength), start, end, ct);
}

internal sealed partial class CompiledGraph
{
    private CompiledRange?[]? _ranges;

    internal bool BindRange(int first, int last, int units, RangeKernel kernel)
    {
        if ((uint)first >= code.Length || last < first || last >= code.Length) return false;
        var x = code[first].Inputs[0].Slot;
        var y = code[last].Output;
        int a = graph.Offsets[x], b = graph.Offsets[y];
        int nx = graph.Tensors[x].Elements, ny = graph.Tensors[y].Elements;
        if (units < 1 || a < 0 || b < 0 || (a < b + 4L * ny && b < a + 4L * nx)) return false;
        // Every intermediate must be used only inside this range. Reject
        // views since other slots could refer to the same activation.
        for (int i = first; i < last; i++)
        {
            int slot = code[i].Output;
            if (graph.Steps[i].IsView || slot == graph.Output) return false;
            int uses = graph.Consumers[slot];
            for (int j = i + 1; j <= last; j++)
                foreach (var arg in code[j].Inputs)
                    if (arg.Slot == slot) uses--;
            if (uses != 0) return false;
        }
        _ranges ??= new CompiledRange?[code.Length];
        _ranges[first] = new(a / 4, nx, b / 4, ny, last, units, kernel);
        return true;
    }
}
