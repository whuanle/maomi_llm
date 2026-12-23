using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

/// <summary>Lower only an exact linear → view → last-axis softmax tail. Tracing keeps the original graph.</summary>
internal sealed class CtcProjection
{
    private readonly int _workspace;
    private readonly PackedLinear _projection;
    private readonly float[] _bias;
    private readonly int _input, _scratch, _prefix;

    private CtcProjection(FixedGraph graph, PackedLinear projection, float[] bias)
    {
        _prefix = graph.Nodes.Length - 3;
        _workspace = WorkspaceBytes(graph);
        _projection = projection;
        _bias = bias;
        _input = graph.Nodes[_prefix].Inputs[0];
        _scratch = graph.Nodes[_prefix].Output;
    }

    private static bool Match(FixedGraph g)
    {
        if (g.Nodes.Length < 3) return false;
        var linear = g.Nodes[^3];
        var view = g.Nodes[^2];
        var end = g.Nodes[^1];
        if (linear is not { Op: FixedOp.Gemm, TransA: false, TransB: false, Alpha: 1, Beta: 1, Inputs.Length: 3 }
            || view.Op != FixedOp.Reshape || view.Inputs[0] != linear.Output ||
            end.Op != FixedOp.Softmax || end.Output != g.FinalValue || end.Inputs.Length != 1 || end.Inputs[0] != view.Output ||
            end.Axis is not (2 or -1) || g.Graph.Consumers[linear.Output] != 1 || g.Graph.Consumers[view.Output] != 1)
            return false;
        var a = g.Values[linear.Inputs[0]];
        var w = g.Values[linear.Inputs[1]];
        var b = g.Values[linear.Inputs[2]];
        var shape = g.Values[end.Output].Shape;
        return shape is [1, 40, >= 2] && !a.Constant && a.Shape is [40, > 0] &&
            w.TensorSlot >= 0 && b.TensorSlot >= 0 &&
            w.Shape.AsSpan().SequenceEqual([a.Shape[1], shape[2]]) &&
            b.Shape.AsSpan().SequenceEqual([shape[2]]) &&
            g.Values[linear.Output].Shape.AsSpan().SequenceEqual([40, shape[2]]) &&
            g.Values[view.Output].Shape.AsSpan().SequenceEqual(shape);
    }

    // Reuse the original Gemm slot. Inclusive lifetimes keep it disjoint from the input.
    internal static int WorkspaceBytes(FixedGraph graph)
    {
        if (!Match(graph)) return graph.Plan.PeakWorkspaceBytes;
        int prefix = graph.Nodes.Length - 3;
        int columns = graph.Values[graph.FinalValue].Shape[2];
        int peak = checked(graph.Offsets[graph.Nodes[prefix].Output] + PackedLinear.FastTileRows * columns * sizeof(float));
        foreach (var buffer in graph.Plan.Buffers)
            if (buffer.Lifetime.FirstOperation < prefix)
                peak = Math.Max(peak, checked(buffer.Offset + buffer.Lifetime.ByteLength));
        return peak;
    }

    internal static ulong Reservation(FixedGraph graph)
    {
        if (!Match(graph)) return 0;
        var ids = graph.Nodes[^3].Inputs;
        return checked(256UL + sizeof(float) * ((ulong)graph.Values[ids[1]].Elements + (ulong)graph.Values[ids[2]].Elements));
    }

    internal static CtcProjection? Create(FixedGraph graph, GraphSlots context, CancellationToken ct)
    {
        if (!Match(graph)) return null;
        var ids = graph.Nodes[^3].Inputs;
        var w = graph.Values[ids[1]];
        var b = graph.Values[ids[2]];
        PackedLinear? packed = null;
        context.WithTensorBytes(w.TensorSlot, 0, checked(w.Elements * 4), (data, _) =>
            packed = PackedLinear.Pack(MemoryMarshal.Cast<byte, float>(data), w.Shape[0], w.Shape[1], ct), 0);
        var bias = new float[b.Elements];
        context.WithTensorBytes(b.TensorSlot, 0, checked(b.Elements * 4), static (data, dst) =>
            MemoryMarshal.Cast<byte, float>(data).CopyTo(dst), bias);
        return new(graph, packed!, bias);
    }

    internal OcrRecResult Recognize(FixedGraphExecutor executor, InferenceContext context, Span<byte> arena,
        IReadOnlyList<string> characters, CancellationToken ct)
    {
        executor.ExecutePrefix(arena, context, ct, null, _prefix, _workspace);
        Span<int> ids = stackalloc int[40];
        Span<float> scores = stackalloc float[40];
        // WorkspaceBytes reserves eight rows. Strict projections reuse the
        // spare four to expand inputs once per tile.
        _projection.Top1(executor.Kernels, executor.Buffer(arena, _input), _bias,
            executor.Buffer(arena, _scratch, PackedLinear.FastTileRows * _projection.Columns), ids, scores, ct, skipZeroClassScore: true);
        return CtcDecoder.Collapse(ids, scores, characters, ct);
    }
}
