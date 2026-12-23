using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

internal interface ICtcClassifier
{
    void Compute(ReadOnlySpan<float> x, Span<float> logits, CancellationToken ct);
}

/// <summary>Lower only an exact linear → view → last-axis softmax tail. Tracing keeps the original graph.</summary>
internal sealed class CtcProjection
{
    private readonly int _workspace;
    private readonly PackedLinear? _projection;
    private readonly ICtcClassifier? _classifier;
    private readonly float[] _bias;
    private readonly int _input, _scratch, _prefix;

    private CtcProjection(FixedGraph graph, PackedLinear? projection, float[] bias, ICtcClassifier? classifier)
    {
        _prefix = graph.Nodes.Length - 3;
        _classifier = classifier;
        _workspace = WorkspaceBytes(graph, classifier != null);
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
    internal static int WorkspaceBytes(FixedGraph graph, bool allRows = false)
    {
        if (!Match(graph)) return graph.Plan.PeakWorkspaceBytes;
        int prefix = graph.Nodes.Length - 3;
        int columns = graph.Values[graph.FinalValue].Shape[2];
        int rows = allRows ? 40 : PackedLinear.FastTileRows;
        int peak = checked(graph.Offsets[graph.Nodes[prefix].Output] + rows * columns * sizeof(float));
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

    internal static CtcProjection? Create(FixedGraph graph, GraphSlots context, CancellationToken ct,
        IFp32RecognitionPlan? plan = null)
    {
        if (!Match(graph)) return null;
        var ids = graph.Nodes[^3].Inputs;
        var w = graph.Values[ids[1]];
        var b = graph.Values[ids[2]];
        PackedLinear? packed = null;
        ICtcClassifier? classifier = null;
        var bias = new float[b.Elements];
        context.WithTensorBytes(b.TensorSlot, 0, checked(b.Elements * 4), static (data, dst) =>
            MemoryMarshal.Cast<byte, float>(data).CopyTo(dst), bias);
        context.WithTensorBytes(w.TensorSlot, 0, checked(w.Elements * 4), (data, _) =>
        {
            var weights = MemoryMarshal.Cast<byte, float>(data);
            if (plan is null) packed = PackedLinear.Pack(weights, w.Shape[0], w.Shape[1], ct);
            else classifier = plan.PackClassifier(weights, bias, ct);
        }, 0);
        return new(graph, packed, bias, classifier);
    }

    // The tensor API can use its caller-owned output as the full logits buffer.
    // A missing packed classifier requires running the complete original graph.
    internal bool TryProject(FixedGraphExecutor executor, Span<byte> arena, Span<float> logits, CancellationToken ct)
    {
        if (_classifier is null) return false;
        executor.ExecutePrefix(arena, default, ct, null, _prefix, _workspace);
        _classifier.Compute(executor.Buffer(arena, _input), logits, ct);
        return true;
    }

    internal static float Maximum(ReadOnlySpan<float> row, CancellationToken ct)
        => RowSoftmax.Maximum(row, true, ct);

    // Match the FP32 PackedLinear.Top1 policy including ties after rounding,
    // blank suppression and the double-precision retry for close logits.
    private static void Select(ReadOnlySpan<float> row, out int best, out float score, CancellationToken ct)
    {
        float max = Maximum(row, ct);
        best = 0;
        score = 0;
        if (row[0] == max) return;
        double sum = RowSoftmax.SumFast(row, max, ct);
        score = (float)(1 / sum);
        bool strict = false;
        var limit = Vector256.Create(max - 1e-6f);
        while (best <= row.Length - 8 && Vector256.LessThanAll(Vector256.Create(row.Slice(best, 8)), limit))
        {
            if ((best & 2047) == 0) ct.ThrowIfCancellationRequested();
            best += 8;
        }
        while (row[best] != max)
        {
            double gap = (double)max - row[best];
            if (gap <= 1e-6)
            {
                if (!strict)
                {
                    sum = RowSoftmax.Sum(row, max, true, ct);
                    score = (float)(1 / sum);
                    strict = true;
                }
                if ((float)(Math.Exp(-gap) / sum) >= score) break;
            }
            if ((best & 2047) == 0) ct.ThrowIfCancellationRequested();
            best++;
        }
        if (best == 0) score = 0;
    }

    internal OcrRecResult Recognize(FixedGraphExecutor executor, InferenceContext context, Span<byte> arena,
        IReadOnlyList<string> characters, CancellationToken ct)
    {
        executor.ExecutePrefix(arena, context, ct, null, _prefix, _workspace);
        Span<int> ids = stackalloc int[40];
        Span<float> scores = stackalloc float[40];
        if (_classifier != null)
        {
            var logits = executor.Buffer(arena, _scratch);
            _classifier.Compute(executor.Buffer(arena, _input), logits, ct);
            for (int i = 0; i < ids.Length; i++)
                Select(logits.Slice(i * _bias.Length, _bias.Length), out ids[i], out scores[i], ct);
        }
        else
        {
            // Strict projections reuse the spare four rows to expand inputs once per tile.
            _projection!.Top1(executor.Kernels, executor.Buffer(arena, _input), _bias,
                executor.Buffer(arena, _scratch, PackedLinear.FastTileRows * _projection.Columns), ids, scores, ct, skipZeroClassScore: true);
        }
        return CtcDecoder.Collapse(ids, scores, characters, ct);
    }
}
