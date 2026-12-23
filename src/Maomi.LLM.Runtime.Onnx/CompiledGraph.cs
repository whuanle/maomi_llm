using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;
using K = Maomi.LLM.Runtime.Kernels.Scalar.TensorTransformKernels;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph(TensorGraph graph, int opset, Instruction[] code, ReadOnlyMemory<byte>[] constants)
{
    internal TensorGraph Graph => graph;
    internal int Opset => opset;

    private ReadOnlySpan<float> Read(float[] arena, Value v)
    {
        int offset = graph.Offsets[v.Slot];
        return offset < 0 ? MemoryMarshal.Cast<byte, float>(constants[v.Slot].Span) :
            arena.AsSpan(offset / 4, graph.Tensors[v.Slot].Elements);
    }

    internal void Execute(CpuKernelDispatch cpu, float[] arena, CancellationToken ct, int? stop = null, ImageWork? work = null)
    {
        int count = stop ?? code.Length;
        for (int i = 0; i < count; i++)
        {
            ct.ThrowIfCancellationRequested();
            if (graph.Steps[i].IsView) continue;
            var n = code[i];
            if (_ranges?[i] is { } range && range.Last < count)
            {
                if (work == null || !work.TryRun(this, cpu, i, Partition.Custom, arena, ct))
                    range.Execute(arena, 0, range.Units, ct);
                i = range.Last;
                continue;
            }
            var args = n.Inputs;
            if (_swish?[i] is { } swish)
            {
                var input = Read(arena, args[1]);
                i = swish.End;
                Activate(input, arena.AsSpan(graph.Offsets[code[i].Output] / 4, input.Length), swish, ct);
                continue;
            }
            if (cpu.UsesFp32Fma && i > _pool && (n.Op is Op.Relu or Op.Resize) &&
                MatchJoin(i, count, arena) is int join)
            {
                if (work == null || !work.TryRun(this, cpu, join, Partition.Join, arena, ct))
                    JoinPlanes(join, arena, 0, code[join].Shape[1], ct);
                i = join;
                continue;
            }
            if (cpu.UsesFp32Fma && i > _pool && i + 1 < count && (n.Op is Op.Mul or Op.Resize) &&
                CanFuseResidual(i, arena))
            {
                if (work == null || !work.TryRun(this, cpu, i, Partition.Residual, arena, ct))
                    Residual(i, arena, 0, n.Shape[1], ct);
                i++;
                continue;
            }
            if (work != null && i > _pool && (n.Op == Op.Sigmoid || n.Op == Op.Concat && n.Axis == 1 && args.Length <= 16) &&
                n.Shape is [1, _, _, _] && graph.Tensors[n.Output].Elements >= 128 * 1024 &&
                work.TryRun(this, cpu, i, Partition.Stripes, arena, ct)) continue;
            if (work != null && i > _pool && CanSplitPlanes(i, n) &&
                work.TryRun(this, cpu, i, Partition.Planes, arena, ct))
            {
                if (_gates?[i] is { } fused) i = fused.End;
                continue;
            }
            var a = Read(arena, args[0]);
            if (_gates?[i] is { } gate)
            {
                i = gate.End;
                int slot = code[i].Output;
                var result = arena.AsSpan(graph.Offsets[slot] / 4, a.Length);
                if (n.Op == Op.Div) cpu.ErfGate(a, result, gate.Scale, gate.Shift, ct);
                else cpu.HardSwish(a, result, gate.Scale, gate.Shift, ct);
                continue;
            }
            var b = args.Length >= 2 ? Read(arena, args[1]) : default;
            var c = args.Length >= 3 ? Read(arena, args[2]) : default;
            var sa = args[0].Shape;
            var sb = args.Length >= 2 ? args[1].Shape : Array.Empty<int>();
            var sy = n.Shape;
            var y = arena.AsSpan(graph.Offsets[n.Output] / 4, graph.Tensors[n.Output].Elements);
            if (_tokenBias?[i] is { } tokenBias)
            {
                var panels = _tokenPanels?[i];
                var add = code[++i];
                var target = arena.AsSpan(graph.Offsets[add.Output] / 4, y.Length);
                bool alias = a.Overlaps(target);
                var destination = alias ? y : target;
                var offsets = Constant(tokenBias);
                if (panels != null)
                    TokenLinear(a, panels, offsets, destination, sb[0], sb[1], true, ct);
                else if (!TryStreamProjection(a, b, offsets, destination, y, sb[0], sb[1], ct))
                    TokenLinear(a, b, offsets, destination, sb[0], sb[1], false, ct);
                if (alias) y.CopyTo(target);
                continue;
            }
            if (_linear?[i] == true)
            {
                var add = code[++i];
                var result = arena.AsSpan(graph.Offsets[add.Output] / 4, y.Length);
                // Add may reclaim a dead input. Use the original intermediate when it overlaps.
                bool overlaps = a.Overlaps(result);
                cpu.Linear(a, b, Constant(add.Inputs[1]), overlaps ? y : result,
                    a.Length / sb[0], sb[0], sb[1], ct);
                if (overlaps) y.CopyTo(result);
                continue;
            }
            if (i < _pool && _depthBias[i] is { } bias)
            {
                var result = arena.AsSpan(graph.Offsets[code[i + 1].Output] / 4, y.Length);
                bool overlaps = a.Overlaps(result);
                _packed[i]!.Run(cpu, a, Constant(bias), overlaps ? y : result, sa[2], sa[3],
                    n.Strides[0], n.Strides[1], ct: ct);
                i++;
                if (overlaps) y.CopyTo(result);
                continue;
            }
            if (i < _pool && RunChannelsLast(cpu, i, n, a, b, c, y, ct)) continue;
            if (i > _pool && (n.Op is Op.Conv or Op.ConvTranspose) && cpu.UsesFp32Fma && sy[0] == 1)
            {
                var partition = Classify(n);
                if (partition == Partition.Spatial && i + 1 < count && code[i + 1] is { Op: Op.Relu } relu &&
                    relu.Inputs[0].Slot == n.Output && graph.Consumers[n.Output] == 1 && graph.Output != n.Output &&
                    FixedWeights(n))
                {
                    var dest = arena.AsSpan(graph.Offsets[relu.Output] / 4, y.Length);
                    if (!a.Overlaps(dest))
                    {
                        if (work == null || !work.TryRun(this, cpu, i, Partition.SpatialRelu, arena, ct))
                            SpatialRows(n, a, b, c, dest, 0, sy[2], ct, true);
                        i++;
                        continue;
                    }
                }
                if (partition == Partition.Transposed && i + 4 < count && IsUpsamplePair(i, a, arena))
                {
                    if (work == null || !work.TryRun(this, cpu, i, Partition.UpsamplePair, arena, ct))
                        UpsamplePair(arena, i, 0, sa[2], ct);
                    i += 4;
                    continue;
                }
                if (partition == Partition.PixelTiles && i + 6 < count && IsGatedPair(i, n))
                {
                    if (work == null || !work.TryRun(this, cpu, i, Partition.GatedPair, arena, ct))
                        GatedPair(cpu, arena, i, 0, Units(n, partition), ct);
                    i += 6;
                    continue;
                }
                if (work != null && work.TryRun(this, cpu, i, partition, arena, ct)) continue;
                if (partition is Partition.Spatial or Partition.PixelTiles or Partition.Transposed or Partition.PaddedDepthwise)
                {
                    ComputeRange(partition, cpu, n, a, b, c, y, 0, Units(n, partition), ct);
                    continue;
                }
            }
            switch (n.Op)
            {
                case Op.AttentionScratch: break; // Reserved by the planner. The attention kernel initializes it.
                case Op.TokenAttention:
                    int scratch = args[4].Slot;
                    TokenAttention(a, b, c, Read(arena, args[3]), y,
                        arena.AsSpan(graph.Offsets[scratch] / 4, graph.Tensors[scratch].Elements), n, ct);
                    break;
                case Op.Gather: Gather(n, a, b, y, ct); break;
                case Op.Cast: Cast(n, a, y, ct); break;
                case Op.Expand:
                    int length = sy[3];
                    for (int j = 0; j < y.Length; j += length)
                    {
                        ct.ThrowIfCancellationRequested();
                        a.Slice(j / length / sy[2] * length, length).CopyTo(y[j..]);
                    }
                    break;
                case Op.Where:
                    for (int j = 0; j < y.Length; j++)
                    {
                        if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                        y[j] = a[j] != 0 ? b[0] : c[j];
                    }
                    break;
                case Op.Identity: case Op.Squeeze: case Op.Unsqueeze: case Op.Reshape: case Op.Flatten:
                    a.CopyTo(y);
                    break;
                case Op.Add: case Op.Sub: case Op.Mul: case Op.Div: case Op.Pow:
                    var kind = n.Op switch
                    {
                        Op.Add => TensorBinaryOperation.Add, Op.Sub => TensorBinaryOperation.Sub,
                        Op.Mul => TensorBinaryOperation.Mul, Op.Div => TensorBinaryOperation.Div,
                        _ => TensorBinaryOperation.Pow
                    };
                    cpu.Binary(a, sa, b, sb, y, sy, kind, ct);
                    break;
                case Op.Clip:
                    for (int j = 0; j < y.Length; j++)
                    {
                        if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                        y[j] = MathF.Min(c[0], MathF.Max(b[0], a[j]));
                    }
                    break;
                case Op.Sigmoid: cpu.Sigmoid(a, y, ct); break;
                case Op.Erf: cpu.Erf(a, y, ct); break;
                case Op.HardSigmoid: K.Unary(a, y, TensorUnaryOperation.HardSigmoid, n.Alpha, n.Beta, ct); break;
                case Op.HardSwish: HardSwish(a, y, ct); break;
                case Op.Relu:
                    if (cpu.UsesFp32Fma) Relu(a, y, ct);
                    else K.Unary(a, y, TensorUnaryOperation.Relu, ct: ct);
                    break;
                case Op.Sqrt: K.Unary(a, y, TensorUnaryOperation.Sqrt, ct: ct); break;
                case Op.Softmax:
                    if (n.Axis == sa.Length - 1 && (cpu.UsesFp32Fma && n.Output == graph.Output && sa[^1] >= 1024 ||
                        _tokenFast && sa.Length == 4 && sa[^1] >= 8))
                        OutputSoftmax(a, y, sa[^1], ct);
                    else cpu.Softmax(a, sa, y, n.Axis, n.FlattenSoftmax, ct);
                    break;
                case Op.Transpose: K.Transpose(a, sa, y, sy, n.Axes, ct); break;
                case Op.Slice: K.Slice(a, sa, y, sy, n.Axes, n.Steps, ct); break;
                case Op.ReduceMean:
                    if (sa.Length == 4 && n.Axes is [2, 3])
                        PlaneMeans(a, y, false, ct);
                    else if (!Models.RowMean.TryReduce(cpu, a, sa, y, n.Axes, ct))
                        K.ReduceMean(a, sa, y, sy, n.Axes, n.Keep, ct);
                    break;
                case Op.Concat:
                    int offset = 0;
                    foreach (var input in args)
                    {
                        K.ConcatPart(Read(arena, input), input.Shape, y, sy, n.Axis, offset, ct);
                        offset += input.Shape[n.Axis];
                    }
                    break;
                case Op.Resize:
                    Upsample(a, y, sy[3], n.Axis, ct);
                    break;
                case Op.ConvTranspose:
                    Transpose2x2(a, b, y, sa, sy[1], ct);
                    break;
                case Op.Conv:
                    cpu.Conv2D(a, sa, b, sb, c, y, sy, n.Strides, n.Pads, n.Dilations, n.Groups, ct);
                    break;
                case Op.MatMul:
                    // A broadcast operand cannot be walked with equal per-head strides.
                    if (_tokenFast && sa.Length == 4 && sb.Length == 4 && sa[0] == sb[0] && sa[1] == sb[1] &&
                        sb[3] % 16 == 0 && sa[3] <= 8192)
                        TokenMatMul(a, b, y, sa[2], sa[3], sb[3], ct);
                    else cpu.MatMul(a, sa, b, sb, y, sy, ct);
                    break;
                case Op.Gemm:
                    if (args.Length == 3 && args[2].Shape is [var width] && width == sy[1]
                        && !n.TransA && !n.TransB && n.Alpha == 1 && n.Beta == 1)
                        cpu.Linear(a, b, c, y, sa[0], sa[1], sy[1], ct);
                    else
                        K.Gemm(a, sa, b, sb, c.IsEmpty ? [0f] : c, c.IsEmpty ? [] : args[2].Shape,
                            y, sy, n.TransA, n.TransB, n.Alpha, n.Beta, ct);
                    break;
                case Op.LSTM:
                    Lstm(n, a, b, c,
                        n.Bias < 0 ? default : Read(arena, args[n.Bias]),
                        n.InitialH < 0 ? default : Read(arena, args[n.InitialH]),
                        n.InitialC < 0 ? default : Read(arena, args[n.InitialC]), y, ct);
                    break;
                case Op.MaxPool:
                case Op.AveragePool: Pool(a, sa, y, n, ct, i == _pool, cpu.UsesFp32Fma); break;
                case Op.GlobalAveragePool:
                    PlaneMeans(a, y, true, ct);
                    break;
                case Op.BatchNormalization:
                    Normalize(a, sa, b, c, Read(arena, args[3]), Read(arena, args[4]), y, n.Alpha, ct, i < _pool);
                    break;
                default: throw new InvalidOperationException("Uncompiled ONNX operation.");
            }
        }
    }

    private static void Normalize(ReadOnlySpan<float> x, int[] shape, ReadOnlySpan<float> scale,
        ReadOnlySpan<float> bias, ReadOnlySpan<float> mean, ReadOnlySpan<float> variance,
        Span<float> y, float epsilon, CancellationToken ct, bool channelsLast)
    {
        if (channelsLast && scale.Length <= 256 && scale.Length % System.Numerics.Vector<float>.Count == 0)
        {
            NormalizeChannels(x, scale, bias, mean, variance, y, epsilon, ct);
            return;
        }
        int plane = K.Count(shape.AsSpan(2));
        for (int p = 0; p < x.Length; p += plane)
        {
            int c = p / plane % shape[1];
            float factor = scale[c] / MathF.Sqrt(variance[c] + epsilon);
            for (int j = 0; j < plane; j++)
            {
                if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                int index = channelsLast ? j * shape[1] + c : p + j;
                y[index] = (x[index] - mean[c]) * factor + bias[c];
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Upsample(ReadOnlySpan<float> input, Span<float> output, int width, int scale, CancellationToken ct)
    {
        int source = 0;
        for (int pos = 0; pos < output.Length; pos += width * scale)
        {
            ct.ThrowIfCancellationRequested();
            var row = output.Slice(pos, width);
            for (int col = 0; col < width; col += scale) row.Slice(col, scale).Fill(input[source++]);
            for (int i = 1; i < scale; i++) row.CopyTo(output.Slice(pos + width * i, width));
        }
    }

    // IOHW weights with stride equal to the kernel. Each input pixel writes a distinct 2x2 tile.
    private static void Transpose2x2(ReadOnlySpan<float> x, ReadOnlySpan<float> weights, Span<float> output,
        int[] shape, int channels, CancellationToken ct)
    {
        int inputs = shape[1], width = shape[3], plane = shape[2] * width;
        output.Clear();
        for (int batch = 0; batch < shape[0]; batch++)
        for (int o = 0; o < channels; o++)
        for (int i = 0; i < inputs; i++)
        {
            var w = weights.Slice((i * channels + o) * 4, 4);
            int dest = (batch * channels + o) * 4 * plane;
            int src = (batch * inputs + i) * plane;
            for (int row = 0; row < shape[2]; row++, dest += 4 * width)
            {
                ct.ThrowIfCancellationRequested();
                for (int col = 0; col < width; col++)
                {
                    float value = x[src++];
                    int j = dest + col * 2;
                    output[j] += value * w[0];
                    output[j + 1] += value * w[1];
                    output[j + width * 2] += value * w[2];
                    output[j + width * 2 + 1] += value * w[3];
                }
            }
        }
    }

    private static void Pool(ReadOnlySpan<float> x, int[] shape, Span<float> y, Instruction n, CancellationToken ct, bool channelsLast, bool fast)
    {
        int h = shape[2], w = shape[3], pos = 0;
        if (fast && n.Op == Op.MaxPool && !channelsLast && n.Kernel is [2, 2] &&
            n.Strides is [1, 1] && n.Pads is [0, 0, 1, 1])
        {
            MaxPool2x2(x, y, h, w, ct);
            return;
        }
        if (n.Op == Op.AveragePool && channelsLast && h == 3 && w % 2 == 0 && n.Strides is [3, 2] &&
            n.Kernel is [3, 2] && n.Pads is [0, 0, 0, 0])
        {
            Pool3x2(x, shape[1], w, y, ct);
            return;
        }
        for (int plane = 0; plane < x.Length; plane += h * w)
        for (int r = 0; r < n.Shape[2]; r++)
        for (int col = 0; col < n.Shape[3]; col++)
        {
            ct.ThrowIfCancellationRequested();
            long top = (long)r * n.Strides[0] - n.Pads[0], left = (long)col * n.Strides[1] - n.Pads[1];
            int y0 = (int)Math.Max(top, 0), y1 = (int)Math.Min(h, top + n.Kernel[0]);
            int x0 = (int)Math.Max(left, 0), x1 = (int)Math.Min(w, left + n.Kernel[1]);
            double sum = n.Op == Op.MaxPool ? double.NegativeInfinity : 0;
            for (int row = y0; row < y1; row++)
            for (int j = x0; j < x1; j++)
            {
                if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                int pixel = row * w + j;
                float value = x[channelsLast ? pixel * shape[1] + plane / (h * w) : plane + pixel];
                sum = n.Op == Op.MaxPool ? Math.Max(sum, value) : sum + value;
            }
            long count = n.Keep ? (long)n.Kernel[0] * n.Kernel[1] : (y1 - y0) * (x1 - x0);
            y[pos++] = (float)(n.Op == Op.MaxPool ? sum : sum / count);
        }
    }
}
