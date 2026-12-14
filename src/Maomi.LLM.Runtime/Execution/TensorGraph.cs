using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Execution;

public enum TensorSource { Intermediate, Input, Constant }

/// <summary>Logical tensor slot. Constant payloads are bound by the model adapter.</summary>
public sealed class GraphTensor
{
    public GraphTensor(string name, ReadOnlySpan<int> shape, TensorSource source = TensorSource.Intermediate)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        if (!Enum.IsDefined(source)) throw new ArgumentOutOfRangeException(nameof(source));
        Name = name;
        Shape = Array.AsReadOnly(shape.ToArray());
        Elements = TensorTransformKernels.Count(shape);
        Source = source;
    }
    public string Name { get; }
    public IReadOnlyList<int> Shape { get; }
    public int Elements { get; }
    public TensorSource Source { get; }
}

/// <summary>One ordered operation. A view aliases its first input and may only change its logical shape.</summary>
public sealed class GraphStep
{
    public GraphStep(string name, string operation, ReadOnlySpan<int> inputs, int output, bool view = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(name);
        ArgumentException.ThrowIfNullOrWhiteSpace(operation);
        Name = name;
        Operation = operation;
        Inputs = Array.AsReadOnly(inputs.ToArray());
        Output = output;
        IsView = view;
    }
    public string Name { get; }
    public string Operation { get; }
    public IReadOnlyList<int> Inputs { get; }
    public int Output { get; }
    public bool IsView { get; }
}

/// <summary>
/// Static, single-assignment CPU graph. Slots address four-byte elements in one arena, or
/// external constants (offset -1). Kernel attributes and shape rules belong to the lowering adapter.
/// </summary>
public sealed class TensorGraph
{
    private TensorGraph(GraphTensor[] tensors, GraphStep[] steps, int output, ExecutionPlan plan,
        int[] offsets, int[] consumers)
    {
        Tensors = Array.AsReadOnly(tensors);
        Steps = Array.AsReadOnly(steps);
        Output = output;
        Plan = plan;
        Offsets = Array.AsReadOnly(offsets);
        Consumers = Array.AsReadOnly(consumers);
    }

    public IReadOnlyList<GraphTensor> Tensors { get; }
    public IReadOnlyList<GraphStep> Steps { get; }
    public int Output { get; }
    public ExecutionPlan Plan { get; }
    public IReadOnlyList<int> Offsets { get; }
    public IReadOnlyList<int> Consumers { get; }

    public static TensorGraph Compile(IReadOnlyList<GraphTensor> tensors, IReadOnlyList<GraphStep> steps,
        int output, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(tensors);
        ArgumentNullException.ThrowIfNull(steps);
        ct.ThrowIfCancellationRequested();
        var slots = tensors.ToArray();
        var ops = steps.ToArray();
        if (ops.Length == 0 || (uint)output >= slots.Length) throw new ArgumentException("Missing graph output.");
        int count = slots.Length;
        var root = new int[count];
        var first = new int[count];
        var last = new int[count];
        var uses = new int[count];
        var names = new HashSet<string>(StringComparer.Ordinal);
        for (int i = 0; i < count; i++)
        {
            if (slots[i] is null || !names.Add(slots[i].Name)) throw new ArgumentException("Invalid or duplicate tensor.");
            root[i] = slots[i].Source == TensorSource.Intermediate ? -1 : i;
        }
        names.Clear();
        for (int i = 0; i < ops.Length; i++)
        {
            ct.ThrowIfCancellationRequested();
            var op = ops[i];
            if (op is null || !names.Add(op.Name) || (uint)op.Output >= count || root[op.Output] != -1)
                throw new ArgumentException("Invalid operation or redefined tensor.");
            foreach (int id in op.Inputs)
            {
                if ((uint)id >= count || root[id] < 0) throw new ArgumentException("Unbound or forward tensor reference.");
                uses[id]++;
                last[root[id]] = i;
            }
            int dest = op.Output;
            if (op.IsView)
            {
                if (op.Inputs.Count == 0 || slots[op.Inputs[0]].Source == TensorSource.Constant ||
                    slots[dest].Elements != slots[op.Inputs[0]].Elements ||
                    op.Inputs.Skip(1).Any(id => slots[id].Source != TensorSource.Constant))
                    throw new ArgumentException("A view requires equal storage and constant shape parameters.");
                root[dest] = root[op.Inputs[0]];
            }
            else
            {
                root[dest] = dest;
                first[dest] = last[dest] = i;
            }
        }
        if (root.Contains(-1) || slots[output].Source != TensorSource.Intermediate)
            throw new ArgumentException("Unproduced tensor or invalid output.");
        last[root[output]] = ops.Length - 1;
        List<BufferLifetime> lives = [];
        for (int i = 0; i < count; i++)
            if (root[i] == i && slots[i].Source != TensorSource.Constant)
                lives.Add(new(slots[i].Name, checked(slots[i].Elements * sizeof(float)), 64, first[i], last[i]));
        var plan = BufferLifetimePlanner.Plan(ops.Select(s => s.Name).ToArray(), lives);
        var offsets = new int[count];
        int index = 0;
        for (int i = 0; i < count; i++)
            if (root[i] == i) offsets[i] = slots[i].Source == TensorSource.Constant ? -1 : plan.Buffers[index++].Offset;
        for (int i = 0; i < count; i++) offsets[i] = offsets[root[i]];
        return new(slots, ops, output, plan, offsets, uses);
    }
}
