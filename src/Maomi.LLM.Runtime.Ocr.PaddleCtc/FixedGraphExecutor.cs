using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;
using Maomi.LLM.Runtime.Kernels.X86;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Inference;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

internal interface IFixedGraphTrace { void Node(string name, ReadOnlySpan<float> values); }
// Synchronous only: caller holds either a legacy lease/arena borrow or a Core
// InferenceContext scratch borrow, with CPU admission. No span survives a callback.
internal sealed class FixedGraphExecutor(FixedGraph graph, CpuKernelDispatch cpu, ModelLease? lease = null, ChannelsLastPlan? region = null)
{
    internal FixedGraphExecutor(FixedGraph graph, CpuKernelMode mode, ModelLease? lease = null)
        : this(graph, CpuKernelDispatch.Prepare(new() { Mode = mode }), lease) { }
    internal CpuKernelDispatch Kernels => cpu;
    internal Span<float> Input(Span<byte> arena) => Buffer(arena, 0);
    internal ReadOnlySpan<float> Output(Span<byte> arena) => Buffer(arena, graph.FinalValue);
    internal Span<float> Buffer(Span<byte> arena, int id)
        => Buffer(arena, id, graph.Values[id].Elements);
    internal Span<float> Buffer(Span<byte> arena, int id, int count)
    {
        if ((uint)count > graph.Values[id].Elements) throw new ArgumentOutOfRangeException(nameof(count));
        return MemoryMarshal.Cast<byte, float>(arena.Slice(graph.Offsets[id], checked(count * sizeof(float))));
    }
    internal void Execute(Span<byte> arena, CancellationToken ct, IFixedGraphTrace? trace = null)
        => Execute(arena, default, ct, trace);
    internal void Execute(Span<byte> arena, InferenceContext context, CancellationToken ct, IFixedGraphTrace? trace = null)
    {
        ExecutePrefix(arena, context, ct, trace, graph.Nodes.Length, graph.Plan.PeakWorkspaceBytes);
    }
    internal void ExecutePrefix(Span<byte> arena, InferenceContext context, CancellationToken ct,
        IFixedGraphTrace? trace, int length, int requiredBytes)
    {
        var g = graph;
        Span<float> traceBuffer = default;
        if (trace is not null && region is not null)
        {
            traceBuffer = MemoryMarshal.Cast<byte, float>(arena[g.Plan.PeakWorkspaceBytes..]);
            arena = arena[..g.Plan.PeakWorkspaceBytes];
        }
        if (arena.Length < requiredBytes || arena.Length > g.Plan.PeakWorkspaceBytes) throw new ArgumentException("OCR arena shape mismatch.");
        ct.ThrowIfCancellationRequested();
        for (int i = 0; i < length; i++)
        {
            var node = g.Nodes[i];
            ct.ThrowIfCancellationRequested();
            if (region is not null && i <= region.End &&
                region.Execute(i, g, this, arena, trace is not null, ct, out int skip, length))
            {
                i += skip;
            }
            else if (node.Op == FixedOp.Conv && trace is null && region is null &&
                cpu.Mode == CpuKernelMode.Avx2 && cpu.UsesFma && !cpu.AllowFp32Accumulation &&
                i + ClippedSwish.Length < length &&
                (DepthwiseSwish.Matches(g, i) || MatchesPointwiseSwish(i, arena.Length)))
            {
                Bind(new() { Owner = this, Arena = arena, Node = node, Ct = ct, Context = context, SwishIndex = i + 1 });
                i += ClippedSwish.Length;
                continue;
            }
            else if (node.Activation is { } activation && trace is null &&
                cpu.Mode == CpuKernelMode.Avx2 && i + ClippedSwish.Length <= length)
            {
                i += ClippedSwish.Length - 1;
                activation.Run(Buffer(arena, node.Inputs[0]), Buffer(arena, g.Nodes[i].Output), ct);
                continue;
            }
            else if (trace is null && region is null && node.Op == FixedOp.Add && g.Folded is { } weights &&
                cpu.Mode == CpuKernelMode.Avx2 && i > 0 && i + 4 < length && ChannelsLastPlan.CanFuse(g, i - 1))
            {
                var gate = g.Nodes[i + 1];
                var affine = new ChannelsLastPlan.Affine(weights[g.Values[node.Inputs[1]].TensorSlot][0],
                    weights[g.Values[g.Nodes[i + 3].Inputs[0]].TensorSlot][0],
                    weights[g.Values[g.Nodes[i + 4].Inputs[1]].TensorSlot][0]);
                i += 4;
                ChannelsLastPlan.AffineSwish(Buffer(arena, node.Inputs[0]), Buffer(arena, g.Nodes[i].Output),
                    gate.Alpha, gate.Beta, affine, ct);
                continue;
            }
            else if (trace is null && g.FuseHardSwish[i] && i + 1 < length)
            {
                cpu.HardSwish(Buffer(arena, node.Inputs[0]), Buffer(arena, g.Nodes[++i].Output), node.Alpha, node.Beta, ct);
                continue;
            }
            else if (!g.Graph.Steps[i].IsView)
                Bind(new() { Owner = this, Arena = arena, Node = node, Ct = ct, Context = context });
            if (trace is null) continue;
            var result = Buffer(arena, node.Output);
            if (region is not null && i < region.End)
            {
                int channels = g.Values[node.Output].Shape[1];
                int pixels = result.Length / channels;
                var planar = traceBuffer[..result.Length];
                TensorTransformKernels.Transpose(result, [1, pixels, channels], planar,
                    [1, channels, pixels], [0, 2, 1], ct);
                trace.Node(node.Name, planar);
            }
            else trace.Node(node.Name, result);
        }
        ct.ThrowIfCancellationRequested();
    }
    private bool MatchesPointwiseSwish(int i, int arenaLength)
    {
        var n = graph.Nodes[i];
        var next = graph.Nodes[i + 1];
        // PreparePointwise has checked the geometry and scratch lifetimes.
        // The compact convolution and expanded activation must occupy distinct slots.
        return n.PointwiseScratchOffset >= 0 && n.PointwiseScratchOffset < arenaLength &&
            next.Activation is not null && next.Inputs[0] == n.Output && graph.Graph.Consumers[n.Output] == 1 &&
            graph.Offsets[n.Output] != graph.Offsets[graph.Nodes[i + ClippedSwish.Length].Output];
    }

    private void Bind(Binding state)
    {
        var g = graph;
        if (state.Next == state.Node.Inputs.Length) { Run(state); return; }
        int id = state.Node.Inputs[state.Next]; var value = g.Values[id];
        if (value.Integers is not null || value.Empty) { state.Set(default); Bind(state); }
        else if (value.TensorSlot < 0) { state.Set(Buffer(state.Arena, id)); Bind(state); }
        else if (value.Elements == 0) { state.Set(default); Bind(state); }
        else if (g.Folded is { } weights) { state.Set(weights[value.TensorSlot]); Bind(state); }
        else if (lease is not null) lease.WithTensorBytes(value.TensorSlot, 0, checked(value.Elements * 4), static (bytes, s) => { s.Set(MemoryMarshal.Cast<byte, float>(bytes)); s.Owner.Bind(s); }, state);
        else state.Context.WithTensorBytes(value.TensorSlot, 0, checked(value.Elements * 4), static (bytes, s) => { s.Set(MemoryMarshal.Cast<byte, float>(bytes)); s.Owner.Bind(s); }, state);
    }
    internal ref struct Binding
    {
        internal FixedGraphExecutor Owner;
        internal Span<byte> Arena;
        internal FixedNode Node;
        internal CancellationToken Ct;
        internal InferenceContext Context;
        internal int Next, SwishIndex;
        internal ReadOnlySpan<float> A, B, C, D, E;
        internal void Set(ReadOnlySpan<float> value) { switch (Next++) { case 0: A = value; break; case 1: B = value; break; case 2: C = value; break; case 3: D = value; break; case 4: E = value; break; default: throw new InvalidOperationException("Fixed operand cap."); } }
        internal readonly ReadOnlySpan<float> Get(int index) => index switch { 0 => A, 1 => B, 2 => C, 3 => D, 4 => E, _ => throw new ArgumentOutOfRangeException(nameof(index)) };
    }
    private void Run(Binding s)
    {
        var g = graph; var n = s.Node; var v = g.Values; var ct = s.Ct;
        ReadOnlySpan<int> sa = v[n.Inputs[0]].Shape, sy = v[n.Output].Shape;
        Span<float> y = Buffer(s.Arena, n.Output);
        switch (n.Op)
        {
            case FixedOp.Conv:
                if (n.Convolution != null)
                {
                    n.Convolution(s.A, s.B, s.C, y, ct);
                    break;
                }
                if (n.StemScratchOffset >= 0 && n.StemScratchOffset <= s.Arena.Length - StrideTwoStem.Bytes &&
                    cpu.Mode == CpuKernelMode.Avx2 && cpu.UsesFma && !cpu.AllowFp32Accumulation)
                {
                    StrideTwoStem.Run(s.A, s.B, s.C, y, s.Arena[n.StemScratchOffset..], ct);
                    break;
                }
                if (s.SwishIndex != 0)
                {
                    int result = g.Nodes[s.SwishIndex + ClippedSwish.Length - 1].Output;
                    var destination = Buffer(s.Arena, result);
                    var swish = g.Nodes[s.SwishIndex].Activation!;
                    if (n.PointwiseScratchOffset < 0)
                    {
                        DepthwiseSwish.Run(s.A, s.B, s.C, destination, sa[2], n.Strides[0], swish, ct);
                        break;
                    }
                    if (!Avx2Convolution.TryPackedPointwiseCompact(s.A, s.B, s.C, y, sa[2] * sa[3],
                        s.Arena[n.PointwiseScratchOffset..], cpu.AllowAvx512, ct, sa[3], out int start, out int skip))
                        cpu.Conv2D(s.A, sa, s.B, v[n.Inputs[1]].Shape, s.C, y, sy, n.Strides, n.Pads, n.Dilations, n.Groups, ct);
                    // All input and scratch reads are complete. The activation can now
                    // reuse their arena space even if it aliases the convolution input.
                    if (skip == 0) swish.Run(y, destination, ct);
                    else swish.RunExpanded(y, destination, sa[3], start, skip, ct);
                    break;
                }
                if (n.PointwiseScratchOffset >= 0 && n.PointwiseScratchOffset < s.Arena.Length &&
                    cpu.Mode == CpuKernelMode.Avx2 && cpu.UsesFma && !cpu.AllowFp32Accumulation &&
                    Avx2Convolution.TryPackedPointwise(s.A, s.B, s.C, y, sa[2] * sa[3],
                        s.Arena[n.PointwiseScratchOffset..], cpu.AllowAvx512, ct, sa[3])) break;
                cpu.Conv2D(s.A, sa, s.B, v[n.Inputs[1]].Shape, s.C, y, sy, n.Strides, n.Pads, n.Dilations, n.Groups, ct); break;
            case FixedOp.ConvTranspose:
                NchwKernels.ConvTranspose2(s.A, sa, s.B, v[n.Inputs[1]].Shape, s.C, y, sy, ct); break;
            case FixedOp.Add: case FixedOp.Sub: case FixedOp.Mul: case FixedOp.Div: case FixedOp.Pow:
                TensorBinaryOperation op = n.Op switch { FixedOp.Add => TensorBinaryOperation.Add, FixedOp.Sub => TensorBinaryOperation.Sub, FixedOp.Mul => TensorBinaryOperation.Mul, FixedOp.Div => TensorBinaryOperation.Div, _ => TensorBinaryOperation.Pow };
                cpu.Binary(s.A, sa, s.B, v[n.Inputs[1]].Shape, y, sy, op, ct); break;
            case FixedOp.Clip:
                if (s.B.Length != 1 || s.C.Length != 1) throw new InvalidDataException("Frozen Clip scalar bounds.");
                TensorTransformKernels.UnaryCore(s.A, y, TensorUnaryOperation.Clip, s.B[0], s.C[0],
                    cpu.Mode == CpuKernelMode.Avx2, ct); break;
            case FixedOp.HardSigmoid: TensorTransformKernels.Unary(s.A, y, TensorUnaryOperation.HardSigmoid, n.Alpha, n.Beta, ct); break;
            case FixedOp.Relu: TensorTransformKernels.Unary(s.A, y, TensorUnaryOperation.Relu, ct: ct); break;
            case FixedOp.Sqrt: TensorTransformKernels.Unary(s.A, y, TensorUnaryOperation.Sqrt, ct: ct); break;
            case FixedOp.Sigmoid: cpu.Sigmoid(s.A, y, ct); break;
            case FixedOp.GlobalAveragePool: NchwKernels.GlobalAveragePool(s.A, sa, y, sy, ct); break;
            case FixedOp.AveragePool: NchwKernels.AveragePool(s.A, sa, y, sy, n.Kernel, n.Strides, n.Pads, false, ct); break;
            case FixedOp.Reshape: case FixedOp.Squeeze: TensorTransformKernels.Copy(s.A, sa, y, sy, ct); break;
            case FixedOp.Transpose:
                if (!AttentionLayout.TryTranspose(cpu, s.A, sa, y, sy, n.Axes, ct))
                    TensorTransformKernels.Transpose(s.A, sa, y, sy, n.Axes, ct);
                break;
            case FixedOp.ReduceMean:
                // Spatial axes are contiguous in CHW. Flatten each plane to one row,
                // preserving the original double accumulation order (unlike GlobalAveragePool).
                if (sa.Length == 4 && n.Axes is [2, 3] && sy is [_, _, 1, 1] &&
                    sa[0] == sy[0] && sa[1] == sy[1] &&
                    RowMean.TryReduce(cpu, s.A, [y.Length, sa[2] * sa[3]], y, [1], ct)) break;
                if (!RowMean.TryReduce(cpu, s.A, sa, y, n.Axes, ct))
                    TensorTransformKernels.ReduceMean(s.A, sa, y, sy, n.Axes, true, ct);
                break;
            case FixedOp.Gemm:
                var sb = v[n.Inputs[1]].Shape;
                var sc = v[n.Inputs[2]].Shape;
                if (!n.TransA && !n.TransB && n.Alpha == 1 && n.Beta == 1 &&
                    sa.Length == 2 && sb.Length == 2 && sy.Length == 2 && sc.Length == 1 &&
                    sa[0] == sy[0] && sa[1] == sb[0] && sb[1] == sy[1] && sc[0] == sy[1])
                    cpu.Linear(s.A, s.B, s.C, y, sa[0], sa[1], sy[1], ct);
                else
                    TensorTransformKernels.Gemm(s.A, sa, s.B, sb, s.C, sc, y, sy, n.TransA, n.TransB, n.Alpha, n.Beta, ct);
                break;
            case FixedOp.Erf: cpu.Erf(s.A, y, ct); break;
            case FixedOp.MatMul: cpu.MatMul(s.A, sa, s.B, v[n.Inputs[1]].Shape, y, sy, ct); break;
            case FixedOp.Slice: TensorTransformKernels.Slice(s.A, sa, y, sy, n.SliceOffsets, n.SliceSteps, ct); break;
            case FixedOp.Softmax: cpu.Softmax(s.A, sa, y, n.Axis, ct); break;
            case FixedOp.Concat:
                int axis = TensorTransformKernels.Axis(n.Axis, sy.Length), total = 0;
                // Validate every source before the first write (all activations are distinct by inclusive planning).
                for (int i = 0; i < n.Inputs.Length; i++) { var sh = v[n.Inputs[i]].Shape; if (sh.Length != sy.Length) throw new InvalidDataException("Concat rank."); for (int a = 0; a < sh.Length; a++) if (a != axis && sh[a] != sy[a]) throw new InvalidDataException("Concat shape."); total = checked(total + sh[axis]); TensorOps.RequireDistinct(s.Get(i), y); }
                if (total != sy[axis]) throw new InvalidDataException("Concat axis extent.");
                int offset = 0; for (int i = 0; i < n.Inputs.Length; i++) { var sh = v[n.Inputs[i]].Shape; TensorTransformKernels.ConcatPart(s.Get(i), sh, y, sy, axis, offset, ct); offset += sh[axis]; } break;
            case FixedOp.Resize: NchwKernels.ResizeNearest(s.A, sa, y, sy, s.C, ct); break;
            default: throw new InvalidDataException("Unregistered fixed operator.");
        }
    }
}
