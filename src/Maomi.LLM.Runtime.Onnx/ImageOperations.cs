using System.Runtime.CompilerServices;
using System.Numerics;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels.Scalar;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    // Include the dispatcher and its cached delegate only for eligible image graphs.
    internal int WorkerBytes(ModelLoader loader)
    {
        if (!loader.Kernels.UsesFp32Fma || loader.CpuScheduler.MaxConcurrency == 1 ||
            Graph.Tensors[0].Shape.Count != 4) return 0;
        for (int i = _pool + 1; i < code.Length; i++)
        {
            var n = code[i];
            if ((n.Op is Op.Conv or Op.ConvTranspose) && n.Shape[0] == 1 && CanShare(n, Classify(n)))
                return 384;
        }
        return 0;
    }

    private static bool CanShare(Instruction n, Partition kind)
    {
        if (kind == Partition.None || Units(n, kind) < 2) return false;
        if (kind is Partition.Planes or Partition.Stripes or Partition.Residual or Partition.Join) return true;
        long macs = (long)n.Shape[1] * n.Shape[2] * n.Shape[3] *
            (n.Op == Op.Conv ? (long)n.Inputs[1].Shape[1] * n.Kernel[0] * n.Kernel[1] : n.Inputs[0].Shape[1]);
        return macs >= 512 * 1024;
    }

    // Only adapters that opt in count running images. A waiting or idle
    // session owns no share. This hint never replaces scheduler admission.
    internal Func<int, int, int>? ImageWorkerLimit { get; set; }
    private int _activeImages;

    internal void RunImage(CpuKernelDispatch cpu, float[] arena, CancellationToken ct, int? stop, ImageWork? work)
    {
        if (ImageWorkerLimit == null)
        {
            Execute(cpu, arena, ct, stop, work);
            return;
        }

        Interlocked.Increment(ref _activeImages);
        try { Execute(cpu, arena, ct, stop, work); }
        finally { Interlocked.Decrement(ref _activeImages); }
    }

    // A worker borrows the session arena only for the duration of RunWorkers.
    // Each range owns complete output pixels or channels, never partial sums.
    internal sealed class ImageWork(CpuScheduler scheduler) : Models.SpareCpuWork(scheduler, 4)
    {
        private readonly int _capacity = scheduler.MaxConcurrency;
        private CompiledGraph? _plan;
        private float[]? _arena;
        private CpuKernelDispatch? _cpu;
        private CancellationToken _ct;
        private int _next, _end, _step;
        private Partition _kind;
        private int _index;

        internal bool TryRun(CompiledGraph plan, CpuKernelDispatch cpu, int index, Partition kind, float[] arena, CancellationToken ct)
        {
            var n = plan.At(index);
            if (kind != Partition.Custom && !CanShare(n, kind)) return false;
            var policy = plan.ImageWorkerLimit;
            int limit = policy?.Invoke(_capacity, Math.Max(1, Volatile.Read(ref plan._activeImages))) ?? 4;
            if (limit < 2) return false;
            int workers = Math.Min(limit, AvailableWorkers);
            if (workers < 2) return false;
            int count = kind == Partition.Custom ? plan._ranges![index]!.Units : Units(n, kind);
            if (count < 2) return false;
            Enter();
            try
            {
                _plan = plan;
                _index = index;
                _arena = arena;
                _cpu = cpu;
                _ct = ct;
                _kind = kind;
                _end = count;
                _step = Math.Max(1, count / (workers * 5));
                _next = 0;
                RunWorkers(Math.Min(count, workers));
                return true;
            }
            finally
            {
                _plan = null;
                _arena = null;
                _cpu = null;
                _ct = default;
                Exit();
            }
        }

        protected override void Drain()
        {
            var plan = _plan!;
            var n = plan.At(_index);
            var arena = _arena!;
            // Bound kernels own their offsets. A compact prefix can omit
            // the original intermediate slots from the session arena.
            if (_kind == Partition.Custom)
            {
                var range = plan._ranges![_index]!;
                while (!Failed)
                {
                    int start = Interlocked.Add(ref _next, _step) - _step;
                    if (start >= _end) return;
                    _ct.ThrowIfCancellationRequested();
                    range.Execute(arena, start, Math.Min(start + _step, _end), _ct);
                }
                return;
            }
            var a = plan.Read(arena, n.Inputs[0]);
            var b = n.Inputs.Length > 1 ? plan.Read(arena, n.Inputs[1]) : default;
            var c = n.Inputs.Length == 3 ? plan.Read(arena, n.Inputs[2]) : default;
            var gate = plan._gates?[_index];
            int output = _kind == Partition.SpatialRelu ? plan.At(_index + 1).Output :
                gate == null ? n.Output : plan.At(gate.End).Output;
            var y = arena.AsSpan(plan.Graph.Offsets[output] / 4, plan.Graph.Tensors[output].Elements);
            while (!Failed)
            {
                int start = Interlocked.Add(ref _next, _step) - _step;
                if (start >= _end) return;
                _ct.ThrowIfCancellationRequested();
                int end = Math.Min(start + _step, _end);
                switch (_kind)
                {
                    case Partition.Join: plan.JoinPlanes(_index, arena, start, end, _ct); break;
                    case Partition.Residual: plan.Residual(_index, arena, start, end, _ct); break;
                    case Partition.Stripes: plan.ComputeStripes(_cpu!, n, arena, a, y, start, end, _ct); break;
                    case Partition.UpsamplePair: plan.UpsamplePair(arena, _index, start, end, _ct); break;
                    case Partition.GatedPair: plan.GatedPair(_cpu!, arena, _index, start, end, _ct); break;
                    case Partition.Planes: ComputePlanes(_cpu!, n, gate, a, b, y, start, end, _ct); break;
                    default: ComputeRange(_kind, _cpu!, n, a, b, c, y, start, end, _ct); break;
                }
            }
        }
    }

    internal Instruction At(int index) => code[index];

    // Operations with no cross-channel dependencies can split the same NCHW
    // range on both sides, including per-channel and scalar broadcasts.
    private bool CanSplitPlanes(int i, Instruction n)
    {
        if (n.Inputs[0].Shape is not [1, >= 4, _, _] ||
            graph.Tensors[n.Inputs[0].Slot].Elements < 128 * 1024) return false;
        switch (n.Op)
        {
            case Op.HardSwish: case Op.Relu: case Op.Resize: case Op.GlobalAveragePool: return true;
            case Op.ReduceMean: return n.Axes is [2, 3];
            // Each worker must hit the same vector/tail boundary as the serial gate.
            case Op.Div: return _gates?[i] != null && n.Inputs[0].Shape[2] * n.Inputs[0].Shape[3] % 8 == 0;
            case Op.MaxPool: return n.Kernel is [2, 2] && n.Strides is [1, 1] && n.Pads is [0, 0, 1, 1];
            case Op.Add: case Op.Mul:
                var other = n.Inputs[1];
                return graph.Tensors[other.Slot].Elements == 1 ||
                    other.Shape.AsSpan().SequenceEqual(n.Inputs[0].Shape) ||
                    other.Shape is [1, var c, 1, 1] && c == n.Inputs[0].Shape[1];
            default: return false;
        }
    }

    private static void ComputePlanes(CpuKernelDispatch cpu, Instruction n, Gate? gate,
        ReadOnlySpan<float> a, ReadOnlySpan<float> b, Span<float> y, int start, int end, CancellationToken ct)
    {
        var shape = n.Inputs[0].Shape;
        int channels = shape[1], h = shape[2], w = shape[3], count = end - start;
        int area = h * w, target = y.Length / channels;
        var src = a.Slice(start * area, count * area);
        var dst = y.Slice(start * target, count * target);
        switch (n.Op)
        {
            case Op.Div: cpu.ErfGate(src, dst, gate!.Scale, gate.Shift, ct); break;
            case Op.HardSwish: HardSwish(src, dst, ct); break;
            case Op.Relu: Relu(src, dst, ct); break;
            case Op.Resize: Upsample(src, dst, n.Shape[3], n.Axis, ct); break;
            case Op.GlobalAveragePool: case Op.ReduceMean:
                PlaneMeans(src, dst, n.Op == Op.GlobalAveragePool, ct);
                break;
            case Op.MaxPool: MaxPool2x2(src, dst, h, w, ct); break;
            case Op.Add: case Op.Mul:
                var op = n.Op == Op.Add ? TensorBinaryOperation.Add : TensorBinaryOperation.Mul;
                if (b.Length == 1)
                    cpu.Binary(src, [src.Length], b, [1], dst, [src.Length], op, ct);
                else
                {
                    int width = b.Length / channels;
                    cpu.Binary(src, [count, area], b.Slice(start * width, count * width), [count, width],
                        dst, [count, area], op, ct);
                }
                break;
            default: throw new InvalidOperationException();
        }
    }

    private const int StripeSize = 4096;

    // A batch-one concat along C is a sequence of contiguous copies.
    // Keep sigmoid partitions aligned to the serial SIMD loop's eight lanes.
    private void ComputeStripes(CpuKernelDispatch cpu, Instruction n, float[] arena,
        ReadOnlySpan<float> src, Span<float> dst, int start, int end, CancellationToken ct)
    {
        int left = start * StripeSize, right = Math.Min(end * StripeSize, dst.Length);
        if (n.Op == Op.Sigmoid)
        {
            cpu.Sigmoid(src[left..right], dst[left..right], ct);
            return;
        }
        int pos = 0;
        foreach (var part in n.Inputs)
        {
            var values = Read(arena, part);
            int limit = Math.Min(pos + values.Length, right);
            if (left < limit)
            {
                ct.ThrowIfCancellationRequested();
                values.Slice(left - pos, limit - left).CopyTo(dst[left..limit]);
                left = limit;
            }
            if (left == right) break;
            pos += values.Length;
        }
    }

    internal enum Partition
    {
        None, Custom, Stripes, Join, Residual, Planes, Spatial, SpatialRelu, PixelTiles,
        GatedPair, Pointwise, Depthwise, PaddedDepthwise, Transposed, UpsamplePair
    }

    private static Partition Classify(Instruction n)
    {
        if (n.Op == Op.ConvTranspose)
            return n.Inputs[0].Shape[3] % 8 == 0 ? Partition.Transposed : Partition.None;
        if (n.Dilations is not [1, 1]) return Partition.None;
        int channels = n.Shape[1];
        if (n.Groups == channels && n.Inputs[0].Shape[1] == channels)
        {
            int k = n.Kernel[0];
            if (k is 3 or 5 or 7 && n.Kernel[1] == k && n.Strides is [1, 1] &&
                n.Shape[3] is >= 8 and <= 320 && n.Pads[0] == k / 2 && n.Pads[1] == k / 2 &&
                n.Pads[2] == k / 2 && n.Pads[3] == k / 2)
                return Partition.PaddedDepthwise;
            return Partition.Depthwise;
        }
        if (n.Groups != 1 || channels % 4 != 0) return Partition.None;
        if (n.Kernel is [1, 1] && n.Strides is [1, 1] && n.Pads is [0, 0, 0, 0])
            return channels >= 8 && n.Shape[2] > 1 && n.Shape[2] * n.Shape[3] % 16 == 0 &&
                n.Inputs[0].Shape[1] is >= 32 and <= 1024 ? Partition.PixelTiles : Partition.Pointwise;
        if (n.Kernel is [2, 2] or [3, 3] && n.Strides is [1 or 2, 1 or 2] &&
            channels >= 8 && n.Pads is [0 or 1, 0 or 1, 0 or 1, 0 or 1] && n.Shape[3] >= 16 && n.Inputs[0].Shape[1] <= 128)
            return Partition.Spatial;
        return Partition.None;
    }

    private static int Units(Instruction n, Partition kind) => kind switch
    {
        Partition.Stripes => (n.Shape[1] * n.Shape[2] * n.Shape[3] + StripeSize - 1) / StripeSize,
        Partition.Planes => n.Inputs[0].Shape[1],
        Partition.Spatial or Partition.SpatialRelu => n.Shape[2],
        Partition.Transposed or Partition.UpsamplePair => n.Inputs[0].Shape[2],
        Partition.PixelTiles or Partition.GatedPair => n.Shape[2] * n.Shape[3] / 16,
        Partition.Pointwise => n.Shape[1] / 4,
        _ => n.Shape[1]
    };

    private static void ComputeRange(Partition kind, CpuKernelDispatch cpu, Instruction n,
        ReadOnlySpan<float> x, ReadOnlySpan<float> w, ReadOnlySpan<float> bias, Span<float> y,
        int start, int end, CancellationToken ct)
    {
        var a = n.Inputs[0].Shape;
        var b = n.Inputs[1].Shape;
        var s = n.Shape;
        if (kind == Partition.PixelTiles)
        {
            PointwiseTiles(x, w, bias, y, a[1], s[1], s[2] * s[3], start, end, ct);
            return;
        }
        if (kind is Partition.Spatial or Partition.SpatialRelu)
        {
            SpatialRows(n, x, w, bias, y, start, end, ct, kind == Partition.SpatialRelu);
            return;
        }
        if (kind == Partition.Transposed)
        {
            TransposeRows(x, w, y, a, s[1], start, end, ct);
            return;
        }
        if (kind == Partition.PaddedDepthwise)
        {
            Depthwise(x, w, bias, y, s[2], s[3], b[2], start, end, ct);
            return;
        }
        bool depth = kind == Partition.Depthwise;
        int first = depth ? start : start * 4;
        int count = (end - start) * (depth ? 1 : 4);
        int srcPlane = a[2] * a[3], dstPlane = s[2] * s[3], kernel = w.Length / s[1];
        cpu.Conv2D(depth ? x.Slice(first * srcPlane, count * srcPlane) : x, [1, depth ? count : a[1], a[2], a[3]],
            w.Slice(first * kernel, count * kernel), [count, b[1], b[2], b[3]],
            bias.IsEmpty ? default : bias.Slice(first, count), y.Slice(first * dstPlane, count * dstPlane),
            [1, count, s[2], s[3]], n.Strides, n.Pads, n.Dilations, depth ? count : 1, ct);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void Relu(ReadOnlySpan<float> input, Span<float> output, CancellationToken ct)
    {
        int i = 0;
        for (; i <= input.Length - 8; i += 8)
        {
            if ((i & 4095) == 0) ct.ThrowIfCancellationRequested();
            var v = Vector256.Create(input.Slice(i, 8));
            Positive(v).CopyTo(output[i..]);
        }
        for (; i < input.Length; i++) output[i] = MathF.Max(0, input[i]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void HardSwish(ReadOnlySpan<float> input, Span<float> output, CancellationToken ct)
    {
        var three = new Vector<float>(3);
        var six = new Vector<float>(6);
        int i = 0;
        for (; i <= input.Length - Vector<float>.Count; i += Vector<float>.Count)
        {
            if ((i & 4095) == 0) ct.ThrowIfCancellationRequested();
            var value = new Vector<float>(input[i..]);
            (value * Vector.Clamp(value + three, Vector<float>.Zero, six) / six).CopyTo(output[i..]);
        }
        for (; i < input.Length; i++)
            output[i] = input[i] * Math.Clamp(input[i] + 3, 0, 6) / 6;
    }

    // Interleave four independent planes without changing their accumulation order.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void PlaneMeans(ReadOnlySpan<float> input, Span<float> output, bool single, CancellationToken ct)
    {
        int area = input.Length / output.Length;
        int i = 0;
        for (; i <= output.Length - 4; i += 4)
        {
            var a = input.Slice(i * area, area);
            var b = input.Slice((i + 1) * area, area);
            var c = input.Slice((i + 2) * area, area);
            var d = input.Slice((i + 3) * area, area);
            if (single)
            {
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int j = 0; j < area; j++)
                {
                    if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                    s0 += a[j]; s1 += b[j]; s2 += c[j]; s3 += d[j];
                }
                output[i] = s0 / area;
                output[i + 1] = s1 / area;
                output[i + 2] = s2 / area;
                output[i + 3] = s3 / area;
            }
            else
            {
                double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (int j = 0; j < area; j++)
                {
                    if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                    s0 += a[j]; s1 += b[j]; s2 += c[j]; s3 += d[j];
                }
                output[i] = (float)(s0 / area);
                output[i + 1] = (float)(s1 / area);
                output[i + 2] = (float)(s2 / area);
                output[i + 3] = (float)(s3 / area);
            }
        }
        for (; i < output.Length; i++)
        {
            double sum = 0;
            float fp32 = 0;
            for (int j = 0; j < area; j++)
            {
                if ((j & 1023) == 0) ct.ThrowIfCancellationRequested();
                if (single) fp32 += input[i * area + j];
                else sum += input[i * area + j];
            }
            output[i] = single ? fp32 / area : (float)(sum / area);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void MaxPool2x2(ReadOnlySpan<float> x, Span<float> y, int height, int width, CancellationToken ct)
    {
        for (int pos = 0; pos < x.Length; pos += width)
        {
            ct.ThrowIfCancellationRequested();
            int next = (pos / width + 1) % height == 0 ? pos : pos + width;
            int col = 0;
            for (; col + 8 < width; col += 8)
            {
                if ((col & 4095) == 0) ct.ThrowIfCancellationRequested();
                var a = Vector256.Create(x.Slice(pos + col, 8));
                var b = Vector256.Create(x.Slice(pos + col + 1, 8));
                var c = Vector256.Create(x.Slice(next + col, 8));
                var d = Vector256.Create(x.Slice(next + col + 1, 8));
                var max = Avx.Max(Avx.Max(a, b), Avx.Max(c, d));
                // MAXPS returns the right operand for unordered pairs and tied zeros.
                // Use Math.Max for the rest of a row if either can change the result.
                var unordered = Avx.CompareUnordered(a, b) | Avx.CompareUnordered(c, d);
                if (Avx.MoveMask(unordered | Vector256.Equals(max.AsInt32(), Vector256.Create(int.MinValue)).AsSingle()) != 0)
                    break;
                max.CopyTo(y[(pos + col)..]);
            }
            for (; col < width; col++)
            {
                if ((col & 4095) == 0) ct.ThrowIfCancellationRequested();
                int right = Math.Min(width - 1, col + 1);
                y[pos + col] = Math.Max(Math.Max(x[pos + col], x[pos + right]), Math.Max(x[next + col], x[next + right]));
            }
        }
    }
}
