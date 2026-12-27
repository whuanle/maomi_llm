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
    internal int Input => input;
    internal int Output => output;
    internal CompiledRange Relocate(int source, int destination) =>
        new(source, inputLength, destination, outputLength, last, units, run);

    internal void Execute(float[] arena, int start, int end, CancellationToken ct) =>
        run(arena.AsSpan(input, inputLength), arena.AsSpan(output, outputLength), start, end, ct);
}

internal sealed partial class CompiledGraph
{
    private CompiledRange?[]? _ranges;

    internal int? ImageWorkspaceBytes { get; private set; }

    // Three closed ranges form a linear prefix. Keep its input and final
    // destination fixed. Only the two private boundaries can move, because
    // no instructions outside these ranges can observe them.
    internal void CompactImagePrefix(int middle, int tail)
    {
        if (_ranges?[0] is not { } a || a.Last + 1 != middle ||
            _ranges[middle] is not { } b || b.Last + 1 != tail ||
            _ranges[tail] is not { } c || c.Last >= code.Length - 2 ||
            code[0].Inputs[0].Slot != 0 || graph.Tensors.Count(t => t.Source == Execution.TensorSource.Input) != 1)
            return;

        int x = code[a.Last].Output, y = code[b.Last].Output;
        if (!UsedOnlyWithin(x, middle, b.Last) || !UsedOnlyWithin(y, tail, c.Last) ||
            code[middle].Inputs[0].Slot != x || code[tail].Inputs[0].Slot != y ||
            graph.Output == x || graph.Output == y) return;

        // Place x after the input. Place y after x and the final output.
        // All quantities below are float offsets with 64-byte alignment.
        static int Align(int n) => checked(n + 15) & ~15;
        int first = Align(checked(a.Input + graph.Tensors[0].Elements));
        int last = checked(c.Output + graph.Tensors[code[c.Last].Output].Elements);
        int second = Align(Math.Max(checked(first + graph.Tensors[x].Elements), last));
        int peak = checked((second + graph.Tensors[y].Elements) * sizeof(float));
        foreach (var buffer in graph.Plan.Buffers)
        {
            if (buffer.Lifetime.FirstOperation < c.Last) continue;
            peak = Math.Max(peak, checked(buffer.Offset + buffer.Lifetime.ByteLength));
        }
        if (peak >= graph.Plan.PeakWorkspaceBytes) return;

        _ranges[0] = a.Relocate(a.Input, first);
        _ranges[middle] = b.Relocate(first, second);
        _ranges[tail] = c.Relocate(second, c.Output);
        ImageWorkspaceBytes = peak;

        bool UsedOnlyWithin(int slot, int start, int end)
        {
            int remaining = graph.Consumers[slot];
            for (int i = start; i <= end; i++)
                foreach (var arg in code[i].Inputs)
                    if (arg.Slot == slot) remaining--;
            return remaining == 0;
        }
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
