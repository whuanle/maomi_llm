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
    internal CompiledRange WithScratch(int elements) =>
        new(input, inputLength, output, checked(outputLength + elements), last, units, run);

    internal void Execute(float[] arena, int start, int end, CancellationToken ct) =>
        run(arena.AsSpan(input, inputLength), arena.AsSpan(output, outputLength), start, end, ct);
}

internal sealed partial class CompiledGraph
{
    private CompiledRange?[]? _ranges;

    internal int? ImageWorkspaceBytes { get; private set; }

    // An immediately preceding closed range has only one live result.
    // Its input is dead, so the following range can borrow arena space
    // adjacent to its own output, up to the preceding result's address.
    internal bool BindImageStripe(int first, int last, int units, int scratchElements, RangeKernel kernel)
    {
        if (_ranges?[0] is not { } prefix || prefix.Last + 1 != first ||
            first > last || (uint)last >= code.Length - 2 || scratchElements <= 0 ||
            code[0].Inputs[0].Slot != 0 || graph.Output == 0 ||
            graph.Tensors.Count(t => t.Source == Execution.TensorSource.Input) != 1)
            return false;

        int inputUses = graph.Consumers[0];
        for (int i = 0; i <= prefix.Last; i++)
            foreach (var arg in code[i].Inputs)
                if (arg.Slot == 0) inputUses--;
        if (inputUses != 0) return false;
        int boundary = code[prefix.Last].Output;
        if (code[first].Inputs[0].Slot != boundary || graph.Output == boundary) return false;
        int remaining = graph.Consumers[boundary];
        for (int i = first; i <= last; i++)
            foreach (var arg in code[i].Inputs)
                if (arg.Slot == boundary) remaining--;
        if (remaining != 0) return false;

        int output = code[last].Output;
        long end = graph.Offsets[output] + ((long)graph.Tensors[output].Elements + scratchElements) * sizeof(float);
        if (end > graph.Offsets[boundary] || !BindRange(first, last, units, kernel)) return false;
        _ranges[first] = _ranges[first]!.WithScratch(scratchElements);

        int peak = 0;
        foreach (var buffer in graph.Plan.Buffers)
        {
            if (buffer.Lifetime.FirstOperation > 0 && buffer.Lifetime.FirstOperation < last &&
                buffer.Lifetime.FirstOperation != prefix.Last) continue;
            peak = Math.Max(peak, checked(buffer.Offset + buffer.Lifetime.ByteLength));
        }
        ImageWorkspaceBytes = peak;
        return true;
    }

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
