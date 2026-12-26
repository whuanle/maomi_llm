using System.Numerics;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Kernels;

namespace Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;

/// <summary>One closed backbone region. Its first convolution reads CHW and its last pool writes CHW.
/// All activation offsets remain those of the validated graph.</summary>
internal sealed class ChannelsLastPlan
{
    // A pinned model can execute a closed prefix between the stem and its
    // first reduction. The observer and truncated graph always use full tensors.
    internal delegate bool PrefixKernel(FixedGraphExecutor executor, Span<byte> arena, CancellationToken ct);
    private PrefixKernel? _prefix;
    private int _prefixEnd;
    internal void SetPrefix(int end, PrefixKernel kernel)
    {
        if (end < 1 || end >= End || _prefix != null) throw new ArgumentOutOfRangeException(nameof(end));
        _prefixEnd = end;
        _prefix = kernel;
    }

    internal Layer GetLayer(int i) => _layers[i] ?? throw new InvalidDataException("Expected packed layer.");
    internal readonly record struct Layer(PackedConvolution? Convolution, float[] Bias, bool Compact,
        ClippedSwish? Direct = null, DepthKernel? Depth = null);

    private readonly PoolKernel?[]? _points;
    internal delegate PoolKernel? PackPoint(int node, int inputs, ReadOnlySpan<float> weights, float[] bias);

    internal delegate void DepthKernel(ReadOnlySpan<float> x, Span<float> y, int height, int strideY, CancellationToken ct);
    internal delegate DepthKernel? PackDepth(int channels, int width, int size, int strideX,
        ReadOnlySpan<float> weights, float[] bias);

    internal delegate void PoolKernel(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct);
    private readonly PoolKernel? _pool;
    internal readonly record struct Affine(float Offset, float Scale, float Shift);
    private readonly record struct ErfGate(float Divisor, float Offset);
    private readonly ErfGate?[] _erfGates;
    private readonly Layer?[] _layers;
    private readonly IGate?[]? _gates;

    internal interface IGate
    {
        void Run(ReadOnlySpan<float> x, Span<float> y, CancellationToken ct);
    }

    internal interface IGateFactory
    {
        ulong Bytes(int inputs, int outputs);
        IGate Pack(ReadOnlySpan<float> weights, int inputs, float[] bias, CancellationToken ct);
    }

    private readonly Affine?[] _activations;
    internal int End => _layers.Length - 1;
    internal readonly record struct Layout(int End, ulong ConstantBytes, int TraceBytes, IGateFactory? Gates = null);

    internal static Layout Inspect(FixedGraph g) => Inspect(g, null);

    internal static Layout Inspect(FixedGraph g, IGateFactory? gates)
    {
        int end = Array.FindIndex(g.Nodes, n => n.Op == FixedOp.AveragePool);
        if (end < 1 || g.Nodes[0].Op != FixedOp.Conv) return default;
        int trace = 0;
        ulong bytes = 512 + 64UL * (uint)(end + 1);
        if (gates != null) bytes += 64UL + (ulong)(end + 1) * 8;
        var last = g.Nodes[end];
        if (last.Kernel is not [2 or 3, 2] || !last.Strides.AsSpan().SequenceEqual(last.Kernel) ||
            last.Pads is not [0, 0, 0, 0])
            return default;
        // Only the pooling output may leave the region.
        for (int i = end + 1; i < g.Nodes.Length; i++)
            foreach (int input in g.Nodes[i].Inputs)
                if (input < last.Output && !g.Values[input].Constant) return default;
        for (int i = 0; i <= end; i++)
        {
            var node = g.Nodes[i];
            var src = g.Values[node.Inputs[0]];
            var dst = g.Values[node.Output];
            var x = src.Shape;
            var y = dst.Shape;
            if (y is not [1, > 0, > 0, > 0] || (i != 0 && node.Inputs.Contains(0))) return default;
            trace = Math.Max(trace, checked(dst.Elements * sizeof(float)));
            switch (node.Op)
            {
                case FixedOp.Conv:
                    if (node.Inputs.Length != 3 || x is not [1, > 0, > 0, > 0] || src.Constant ||
                        node.Strides is not [1 or 2, 1 or 2] || node.Dilations is not [1, 1]) return default;
                    var weights = g.Values[node.Inputs[1]];
                    var bias = g.Values[node.Inputs[2]];
                    if (weights.TensorSlot < 0 || bias.TensorSlot < 0 || bias.Elements != y[1] ||
                        weights.Shape is not [_, _, > 0, > 0]) return default;
                    int k = weights.Shape[2], pad = k / 2;
                    bool depthwise = node.Groups != 1;
                    if (i == 0 && (k != 3 || depthwise)) return default;
                    if (node.Groups != (depthwise ? x[1] : 1) ||
                        !weights.Shape.AsSpan().SequenceEqual([y[1], x[1] / node.Groups, k, k]) ||
                        !node.Pads.AsSpan().SequenceEqual([pad, pad, pad, pad]) ||
                        y[2] != (x[2] - 1) / node.Strides[0] + 1 || y[3] != (x[3] - 1) / node.Strides[1] + 1)
                        return default;
                    if (x is [1, _, 1, 1] && k == 1)
                    {
                        if (gates != null && !depthwise) bytes = checked(bytes + gates.Bytes(x[1], y[1]));
                        continue;
                    }
                    if (k == 1 && node.Strides is not [1, 1]) return default;
                    int count = PackedConvolution.PackedElements(x[1], y[1], k, depthwise);
                    bytes = checked(bytes + 256UL + (ulong)(count + y[1]) * sizeof(float));
                    break;
                case FixedOp.AveragePool:
                    if (src.Constant || x is not [1, _, 3, > 0] || x[3] % 2 != 0 ||
                        !y.AsSpan().SequenceEqual([1, x[1], 1, x[3] / 2])) return default;
                    break;
                case FixedOp.GlobalAveragePool:
                case FixedOp.ReduceMean:
                    if (src.Constant || x.Length != 4 || !y.AsSpan().SequenceEqual([1, x[1], 1, 1]) ||
                        node.Op == FixedOp.ReduceMean && node.Axes is not [2, 3]) return default;
                    break;
                case FixedOp.Add:
                case FixedOp.Mul:
                case FixedOp.Div:
                    var rhs = g.Values[node.Inputs[1]];
                    bool sameLeft = x.AsSpan().SequenceEqual(y);
                    bool sameRight = rhs.Shape.AsSpan().SequenceEqual(y);
                    bool channelGate = node.Op == FixedOp.Mul && rhs.Shape.AsSpan().SequenceEqual([1, y[1], 1, 1]);
                    if (!(sameLeft && (sameRight || rhs.Elements == 1 || channelGate) ||
                          sameRight && src.Elements == 1)) return default;
                    if ((src.Constant && src.Elements > 1) || (rhs.Constant && rhs.Elements > 1)) return default;
                    break;
                case FixedOp.Clip:
                    // A flat unary Clip is independent of layout only with scalar bounds.
                    if (node.Inputs.Length != 3 || src.Constant ||
                        g.Values[node.Inputs[1]] is not { TensorSlot: >= 0, Elements: 1 } ||
                        g.Values[node.Inputs[2]] is not { TensorSlot: >= 0, Elements: 1 } ||
                        !x.AsSpan().SequenceEqual(y)) return default;
                    break;
                case FixedOp.HardSigmoid:
                case FixedOp.Erf:
                case FixedOp.Relu:
                    if (!x.AsSpan().SequenceEqual(y)) return default;
                    break;
                default: return default;
            }
        }
        return new(end, bytes, trace, gates);
    }

    internal ChannelsLastPlan(FixedGraph g, Layout layout, GraphSlots context, CancellationToken ct)
        : this(g, layout, context, ct, 0) { }

    internal ChannelsLastPlan(FixedGraph g, Layout layout, GraphSlots context, CancellationToken ct,
        int compactMinimumChannels, int compactMaximumPixels = 2048,
        PoolKernel? pool = null, int[]? directPoints = null, PackDepth? packDepth = null, PackPoint? packPoint = null)
    {
        _pool = pool;
        if (packPoint != null) _points = new PoolKernel?[layout.End];
        _erfGates = new ErfGate?[layout.End + 1];
        _layers = new Layer?[layout.End + 1];
        if (layout.Gates != null) _gates = new IGate?[layout.End + 1];
        _activations = new Affine?[layout.End + 1];
        for (int i = 0; i < layout.End; i++)
        {
            ct.ThrowIfCancellationRequested();
            var n = g.Nodes[i];
            if (n.Op != FixedOp.Conv) continue;
            var input = g.Values[n.Inputs[0]].Shape;
            if (input is [1, _, 1, 1] && g.Values[n.Inputs[1]].Shape[2] == 1)
            {
                if (layout.Gates == null || n.Groups != 1) continue;
                var weights = g.Values[n.Inputs[1]];
                var initial = g.Values[n.Inputs[2]];
                var offsets = new float[initial.Elements];
                context.WithTensorBytes(initial.TensorSlot, 0, initial.Elements * 4, static (data, dest) =>
                    MemoryMarshal.Cast<byte, float>(data).CopyTo(dest), offsets);
                context.WithTensorBytes(weights.TensorSlot, 0, weights.Elements * 4, (data, _) =>
                    _gates![i] = layout.Gates.Pack(MemoryMarshal.Cast<byte, float>(data), input[1], offsets, ct), 0);
                continue;
            }
            var w = g.Values[n.Inputs[1]];
            var b = g.Values[n.Inputs[2]];
            float[] bias = new float[b.Elements];
            context.WithTensorBytes(b.TensorSlot, 0, checked(b.Elements * 4), static (data, dest) =>
                MemoryMarshal.Cast<byte, float>(data).CopyTo(dest), bias);
            PackedConvolution? kernel = null;
            DepthKernel? depth = null;
            PoolKernel? point = null;
            context.WithTensorBytes(w.TensorSlot, 0, checked(w.Elements * 4), (data, _) =>
            {
                var values = MemoryMarshal.Cast<byte, float>(data);
                if (n.Groups != 1 && packDepth != null)
                    depth = packDepth(input[1], input[3], w.Shape[2], n.Strides[1], values, bias);
                if (n.Groups == 1 && w.Shape[2] == 1 && packPoint != null)
                    point = packPoint(i, input[1], values, bias);
                if (depth == null && point == null)
                    kernel = PackedConvolution.Pack(values, input[1], w.Shape[0], w.Shape[2], n.Groups != 1, ct);
            }, 0);
            // A root lifetime includes every alias created by view operations.
            bool canCompact = compactMinimumChannels > 0 && w.Shape[2] == 1 && input[1] >= compactMinimumChannels &&
                input[2] * input[3] >= 120 && input[2] * input[3] <= compactMaximumPixels &&
                g.Plan.Buffers.Any(buffer => buffer.Offset == g.Offsets[n.Inputs[0]] &&
                    buffer.Lifetime.LastOperation == i);
            ClippedSwish? direct = null;
            if (canCompact && directPoints != null && Array.IndexOf(directPoints, i) >= 0 &&
                i + ClippedSwish.Length < layout.End && g.Nodes[i + 1].Inputs[0] == n.Output &&
                g.Graph.Consumers[n.Output] == 1)
            {
                int src = g.Offsets[n.Inputs[0]], dst = g.Offsets[g.Nodes[i + ClippedSwish.Length].Output];
                if (src + 4L * g.Values[n.Inputs[0]].Elements <= dst ||
                    dst + 4L * g.Values[n.Output].Elements <= src)
                    direct = ClippedSwish.Create(g, i + 1, context, direct: true);
            }
            if (point != null) _points![i] = point;
            _layers[i] = new(kernel, bias, canCompact, direct, depth);
            if (i + 4 < layout.End && CanFuseErf(g, i))
            {
                float divisor = context.Scalar(g.Values[g.Nodes[i + 1].Inputs[1]]);
                float offset = context.Scalar(g.Values[g.Nodes[i + 3].Inputs[1]]);
                if (divisor != 0 && float.IsFinite(divisor) && float.IsFinite(offset))
                    _erfGates[i + 1] = new(divisor, offset);
            }
            if (i + 5 < layout.End && CanFuse(g, i))
            {
                _activations[i + 1] = new(context.Scalar(g.Values[g.Nodes[i + 1].Inputs[1]]),
                    context.Scalar(g.Values[g.Nodes[i + 4].Inputs[0]]), context.Scalar(g.Values[g.Nodes[i + 5].Inputs[1]]));
            }
        }
    }

    private static bool CanFuseErf(FixedGraph g, int i)
    {
        int x = g.Nodes[i].Output;
        var divide = g.Nodes[i + 1];
        var erf = g.Nodes[i + 2];
        var add = g.Nodes[i + 3];
        var mul = g.Nodes[i + 4];
        // x is still live at the final multiply, so the destination cannot alias it.
        return divide is { Op: FixedOp.Div, Inputs.Length: 2 } && divide.Inputs[0] == x &&
            g.Values[divide.Inputs[1]] is { TensorSlot: >= 0, Elements: 1 } &&
            erf.Op == FixedOp.Erf && erf.Inputs.AsSpan().SequenceEqual([divide.Output]) &&
            add is { Op: FixedOp.Add, Inputs.Length: 2 } && add.Inputs[0] == erf.Output &&
            g.Values[add.Inputs[1]] is { TensorSlot: >= 0, Elements: 1 } &&
            mul.Op == FixedOp.Mul && mul.Inputs.AsSpan().SequenceEqual([x, add.Output]) &&
            g.Graph.Consumers[divide.Output] == 1 && g.Graph.Consumers[erf.Output] == 1 &&
            g.Graph.Consumers[add.Output] == 1;
    }

    internal static bool CanFuse(FixedGraph g, int i)
    {
        var nodes = g.Nodes;
        var x = nodes[i];
        var offset = nodes[i + 1];
        var gate = nodes[i + 2];
        var product = nodes[i + 3];
        var scale = nodes[i + 4];
        var shift = nodes[i + 5];
        bool ScalarSlot(int id) => g.Values[id] is { TensorSlot: >= 0, Elements: 1 };
        if (!g.FuseHardSwish[i + 2] || offset.Op != FixedOp.Add || offset.Inputs[0] != x.Output ||
            !ScalarSlot(offset.Inputs[1]) || gate.Inputs[0] != offset.Output ||
            scale.Op != FixedOp.Mul || scale.Inputs[1] != product.Output || !ScalarSlot(scale.Inputs[0]) ||
            shift.Op != FixedOp.Add || shift.Inputs[0] != scale.Output || !ScalarSlot(shift.Inputs[1]) ||
            g.Graph.Consumers[offset.Output] != 2 || g.Graph.Consumers[product.Output] != 1 ||
            g.Graph.Consumers[scale.Output] != 1) return false;
        int distance = Math.Abs(g.Offsets[x.Output] - g.Offsets[shift.Output]);
        return distance == 0 || distance >= g.Values[x.Output].Elements * 4;
    }

    internal bool Execute(int i, FixedGraph g, FixedGraphExecutor executor, Span<byte> arena,
        bool trace, CancellationToken ct, out int skip, int length = int.MaxValue)
    {
        skip = 0;
        var n = g.Nodes[i];
        var shape = g.Values[n.Inputs[0]].Shape;
        if (i == 1 && !trace && length > _prefixEnd && _prefix != null && _prefix(executor, arena, ct))
        {
            skip = _prefixEnd - i;
            return true;
        }
        if (!trace && _erfGates[i] is { } erf)
        {
            executor.Kernels.ErfGate(executor.Buffer(arena, n.Inputs[0]), executor.Buffer(arena, g.Nodes[i + 3].Output),
                erf.Divisor, erf.Offset, ct);
            skip = 3;
            return true;
        }
        if (!trace && _activations[i] is { } affine)
        {
            var gate = g.Nodes[i + 1];
            AffineSwish(executor.Buffer(arena, n.Inputs[0]), executor.Buffer(arena, g.Nodes[i + 4].Output),
                gate.Alpha, gate.Beta, affine, ct);
            skip = 4;
            return true;
        }
        if (!trace && _gates?[i] is { } squeeze)
        {
            squeeze.Run(executor.Buffer(arena, n.Inputs[0]), executor.Buffer(arena, n.Output), ct);
            return true;
        }
        if (_layers[i] is { } layer)
        {
            if (layer.Depth != null)
            {
                layer.Depth(executor.Buffer(arena, n.Inputs[0]), executor.Buffer(arena, n.Output),
                    shape[2], n.Strides[0], ct);
                return true;
            }
            var kernel = layer.Convolution;
            var point = _points?[i];
            if (!trace && layer.Compact)
            {
                if (layer.Direct is { } direct && i + ClippedSwish.Length < length)
                {
                    skip = ClippedSwish.Length;
                    var activated = executor.Buffer(arena, g.Nodes[i + skip].Output);
                    CompactPointwise.Run(executor.Kernels, kernel, executor.Buffer(arena, n.Inputs[0]),
                        layer.Bias, activated, shape[1], ct, direct, activated, point);
                    return true;
                }
                var next = g.Nodes[i + 1];
                // Only a closed activation chain consuming this convolution can move before expansion.
                var swish = next.Inputs[0] == n.Output && g.Graph.Consumers[n.Output] == 1 &&
                    i + ClippedSwish.Length < length && i + ClippedSwish.Length <= End ? next.Activation : null;
                if (swish != null) skip = ClippedSwish.Length;
                CompactPointwise.Run(executor.Kernels, kernel, executor.Buffer(arena, n.Inputs[0]), layer.Bias,
                    executor.Buffer(arena, n.Output), shape[1], ct, swish,
                    swish == null ? default : executor.Buffer(arena, g.Nodes[i + skip].Output), point);
                return true;
            }
            if (point != null)
            {
                point(executor.Buffer(arena, n.Inputs[0]), executor.Buffer(arena, n.Output), ct);
                return true;
            }
            kernel!.Run(executor.Kernels, executor.Buffer(arena, n.Inputs[0]), layer.Bias,
                executor.Buffer(arena, n.Output), shape[2], shape[3], n.Strides[0], n.Strides[1], i == 0, ct);
            return true;
        }
        if (n.Op is FixedOp.GlobalAveragePool or FixedOp.ReduceMean)
        {
            var x = executor.Buffer(arena, n.Inputs[0]);
            var y = executor.Buffer(arena, n.Output);
            int c = shape[1], pixels = x.Length / c;
            int channel = 0;
            // Reduce adjacent channels together, preserving the pixel order in each lane.
            for (; channel <= c - Vector<float>.Count; channel += Vector<float>.Count)
            {
                ct.ThrowIfCancellationRequested();
                Vector<float> result;
                if (n.Op == FixedOp.GlobalAveragePool)
                {
                    var sum = Vector<float>.Zero;
                    for (int p = 0; p < pixels; p++) sum += new Vector<float>(x[(p * c + channel)..]);
                    result = sum / pixels;
                }
                else
                {
                    var lo = Vector<double>.Zero;
                    var hi = Vector<double>.Zero;
                    for (int p = 0; p < pixels; p++)
                    {
                        Vector.Widen(new Vector<float>(x[(p * c + channel)..]), out var a, out var b);
                        lo += a;
                        hi += b;
                    }
                    result = Vector.Narrow(lo / pixels, hi / pixels);
                }
                result.CopyTo(y[channel..]);
            }
            for (int k = channel; k < c; k++)
            {
                ct.ThrowIfCancellationRequested();
                if (n.Op == FixedOp.GlobalAveragePool)
                {
                    float sum = 0;
                    for (int p = 0; p < pixels; p++) sum += x[p * c + k];
                    y[k] = sum / pixels;
                }
                else
                {
                    double sum = 0;
                    for (int p = 0; p < pixels; p++) sum += x[p * c + k];
                    y[k] = (float)(sum / pixels);
                }
            }
            return true;
        }
        if (n.Op == FixedOp.Mul && shape.Length == 4 && g.Values[n.Inputs[1]].Shape is [1, _, 1, 1] &&
            !g.Values[n.Inputs[0]].Constant && !g.Values[n.Inputs[1]].Constant)
        {
            var x = executor.Buffer(arena, n.Inputs[0]);
            var gate = executor.Buffer(arena, n.Inputs[1]);
            var y = executor.Buffer(arena, n.Output);
            for (int j = 0; j < x.Length; j += gate.Length)
            {
                ct.ThrowIfCancellationRequested();
                int k = 0;
                for (; k <= gate.Length - Vector<float>.Count; k += Vector<float>.Count)
                    (new Vector<float>(x[(j + k)..]) * new Vector<float>(gate[k..])).CopyTo(y[(j + k)..]);
                for (; k < gate.Length; k++) y[j + k] = x[j + k] * gate[k];
            }
            return true;
        }
        if (i != End) return false;
        var input = executor.Buffer(arena, n.Inputs[0]);
        var output = executor.Buffer(arena, n.Output);
        if (!trace && _pool != null)
        {
            _pool(input, output, ct);
            return true;
        }
        int channels = shape[1], width = shape[3], stride = width * channels;
        for (int x = 0; x < width; x += 2)
        {
            ct.ThrowIfCancellationRequested();
            for (int k = 0; k < channels; k++)
            {
                int j = x * channels + k;
                double sum = (double)input[j] + input[j + channels] + input[j + stride] + input[j + stride + channels];
                // V3 takes one 2x2 window from a three-row feature map.
                if (n.Kernel[0] == 3)
                    sum = sum + input[j + 2 * stride] + input[j + 2 * stride + channels];
                output[k * (width / 2) + x / 2] = (float)(sum / (n.Kernel[0] * 2));
            }
        }
        return true;
    }

    internal static void AffineSwish(ReadOnlySpan<float> x, Span<float> y, float alpha, float beta, Affine a, CancellationToken ct)
    {
        int j = 0;
        for (; j <= x.Length - Vector<float>.Count; j += Vector<float>.Count)
        {
            if ((j & 2047) == 0) ct.ThrowIfCancellationRequested();
            var v = new Vector<float>(x[j..]) + new Vector<float>(a.Offset);
            var gate = Vector.Clamp(v * alpha + new Vector<float>(beta), Vector<float>.Zero, Vector<float>.One);
            (v * gate * a.Scale + new Vector<float>(a.Shift)).CopyTo(y[j..]);
        }
        for (; j < x.Length; j++)
        {
            float v = x[j] + a.Offset;
            y[j] = v * Math.Clamp(v * alpha + beta, 0, 1) * a.Scale + a.Shift;
        }
    }
}
