using System.Numerics;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Kernels;
using Maomi.LLM.Runtime.Memory;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class CompiledGraph
{
    private sealed record Gate(int End, float Scale, float Shift);
    private Gate?[]? _gates;
    private int _pool = -1;
    private Value?[] _depthBias = [];
    private bool[]? _linear;
    private PackedConvolution?[] _packed = [];
    private float[] _zeros = [];

    internal ReadOnlySpan<float> Constant(Value input) => MemoryMarshal.Cast<byte, float>(constants[input.Slot].Span);

    // Populate once before the graph is published. Keep SSA slots, offsets and lifetimes unchanged.
    internal MemoryReservation? Optimize(MemoryBudget budget, long parseBytes, CancellationToken ct)
    {
        FuseOperations();
        if (code[0].Op != Op.Conv || code[0].Inputs[0].Slot != 0) return null;
        int end = Array.FindIndex(code, n => n.Op == Op.AveragePool);
        if (end < 1) return null;

        // All image intermediates must stay within the region until pooling writes planar output.
        var inside = new bool[constants.Length];
        long bytes = 192L + 2L * end * IntPtr.Size;
        int zeros = 0;
        for (int i = 0; i < end; i++)
        {
            ct.ThrowIfCancellationRequested();
            var n = code[i];
            if (n.Shape is not [1, _, _, _] || !Supported(n, i == 0, inside)) return null;
            inside[n.Output] = true;
            if (n.Op != Op.Conv || IsPoint(n) && i != 0) continue;
            int inputs = n.Inputs[0].Shape[1], outputs = n.Shape[1];
            bytes += 128L + 4L * PackedConvolution.PackedElements(inputs, outputs, n.Kernel[0], n.Groups != 1);
            if (n.Inputs.Length == 2) zeros = Math.Max(zeros, outputs);
        }
        if (inside[graph.Output] || !inside[code[end].Inputs[0].Slot]) return null;
        for (int i = end + 1; i < code.Length; i++)
            foreach (var input in code[i].Inputs)
                if (inside[input.Slot]) return null;

        // Leave room for the first session once the transient parser allowance is returned.
        bytes += zeros * 4L;
        long headroom = Math.Max(0, graph.Plan.PeakWorkspaceBytes + 256L - parseBytes);
        if (budget.CapacityBytes - budget.ReservedBytes < bytes + headroom) return null;
        MemoryReservation reservation;
        try { reservation = budget.Reserve(bytes); }
        catch (EngineException e) when (e.Code == EngineError.BudgetExceeded) { return null; }
        try
        {
            _packed = new PackedConvolution?[end];
            _zeros = new float[zeros];
            _depthBias = new Value?[end];
            for (int i = 0; i < end; i++)
            {
                var n = code[i];
                if (n.Op != Op.Conv || IsPoint(n) && i != 0) continue;
                // Fuse bias for short (9 or 25 term) depthwise sums only. Long pointwise
                // projections keep the original post-accumulation Add to limit rounding drift.
                var next = code[i + 1];
                if (n.Groups != 1 && n.Inputs.Length == 2 && graph.Consumers[n.Output] == 1 &&
                    next.Op == Op.Add && next.Inputs[0].Slot == n.Output &&
                    next.Inputs[1].Shape is [1, var c, 1, 1] && c == n.Shape[1] &&
                    !constants[next.Inputs[1].Slot].IsEmpty)
                    _depthBias[i] = next.Inputs[1];
                _packed[i] = PackedConvolution.Pack(Constant(n.Inputs[1]), n.Inputs[0].Shape[1],
                    n.Shape[1], n.Kernel[0], n.Groups != 1, ct);
            }
            _pool = end;
            return reservation;
        }
        catch { reservation.Dispose(); throw; }
    }

    private static bool IsPoint(Instruction n) =>
        n.Inputs[0].Shape is [1, _, 1, 1] && n.Shape is [1, _, 1, 1];

    private bool Supported(Instruction n, bool stem, bool[] inside)
    {
        var x = n.Inputs[0];
        if (n.Op is Op.Add or Op.Mul)
        {
            // One map plus a matching map, scalar or per-channel vector. A planar
            // initializer spanning multiple pixels cannot be read as channels-last.
            bool Map(Value v) => inside[v.Slot] && v.Shape.AsSpan().SequenceEqual(n.Shape);
            bool Vector(Value v) => graph.Tensors[v.Slot].Elements == 1 ||
                v.Shape is [1, var c, 1, 1] && c == n.Shape[1] && v.Slot != 0;
            Value b = n.Inputs[1];
            return Map(x) && (Map(b) || Vector(b)) || Map(b) && Vector(x);
        }
        if (!stem && !inside[x.Slot]) return false;
        switch (n.Op)
        {
            case Op.Identity: case Op.Relu: case Op.Sigmoid: case Op.Erf:
            case Op.HardSigmoid: case Op.GlobalAveragePool: case Op.BatchNormalization:
                return true;
            case Op.ReduceMean: return n.Keep && n.Axes is [2, 3];
            case Op.Div: return graph.Tensors[n.Inputs[1].Slot].Elements == 1;
            case Op.Conv:
                if (constants[n.Inputs[1].Slot].IsEmpty) return false;
                if (!stem && IsPoint(n)) return true; // Both layouts coincide for 1x1 maps.
                int k = n.Kernel[0], inputs = x.Shape[1], outputs = n.Shape[1];
                if (stem && (k != 3 || n.Groups != 1)) return false;
                if (n.Kernel[1] != k || n.Dilations is not [1, 1] || n.Pads.Any(p => p != k / 2)
                    || n.Strides.Any(s => s is not (1 or 2) || k == 1 && s != 1)
                    || outputs is < 16 or > 4096 || outputs % 8 != 0 || inputs > 4096) return false;
                return n.Groups == 1 ? k == 1 || k == 3 && inputs <= 24 :
                    n.Groups == inputs && inputs == outputs && k is 3 or 5;
            default: return false;
        }
    }

    private void FuseOperations()
    {
        // The last Mul consumes the original input, so its destination is distinct
        // from that input under the existing inclusive lifetime plan.
        bool Single(int slot) => graph.Consumers[slot] == 1 && graph.Output != slot;
        bool Product(int i, int x, int y) => code[i].Op == Op.Mul &&
            (code[i].Inputs[0].Slot == x && code[i].Inputs[1].Slot == y ||
             code[i].Inputs[0].Slot == y && code[i].Inputs[1].Slot == x);
        for (int i = 0; i + 1 < code.Length; i++)
        {
            var n = code[i];
            if (!Single(n.Output)) continue;
            // A constant MatMul + per-column bias can use the same FP32 linear
            // kernel as Gemm. Include short, tile-aligned encoder projections.
            // Leave batched attention and long, narrow reductions on MatMul.
            var next = code[i + 1];
            if (n.Op == Op.MatMul && n.Inputs[1].Shape is [var inner, var columns] &&
                (columns >= 1024 || inner <= 256 && columns % 8 == 0) &&
                !constants[n.Inputs[1].Slot].IsEmpty && n.Shape[^2] >= 8 &&
                next.Op == Op.Add && next.Inputs[0].Slot == n.Output &&
                next.Inputs[1].Shape is [var width] && width == n.Shape[^1] &&
                !constants[next.Inputs[1].Slot].IsEmpty)
            {
                _linear ??= new bool[code.Length];
                _linear[i] = true;
            }
            TryFuseSwish(i);
            int x = n.Inputs[0].Slot;
            if (n.Op == Op.HardSigmoid && Product(i + 1, x, n.Output))
            {
                _gates ??= new Gate?[code.Length];
                _gates[i] = new(i + 1, n.Alpha, n.Beta);
            }
            if (n.Op != Op.Div || i + 3 >= code.Length) continue;
            var erf = code[i + 1];
            var add = code[i + 2];
            if (erf.Op != Op.Erf || erf.Inputs[0].Slot != n.Output || !Single(erf.Output)
                || add.Op != Op.Add || add.Inputs[0].Slot != erf.Output || !Single(add.Output)
                || !Product(i + 3, x, add.Output)) continue;
            var divisor = Constant(n.Inputs[1]);
            var shift = Constant(add.Inputs[1]);
            if (divisor.Length == 1 && divisor[0] != 0 && float.IsFinite(divisor[0]) &&
                shift.Length == 1 && float.IsFinite(shift[0]))
            {
                _gates ??= new Gate?[code.Length];
                _gates[i] = new(i + 3, divisor[0], shift[0]);
            }
        }
    }

    private bool RunChannelsLast(CpuKernelDispatch cpu, int i, Instruction n, ReadOnlySpan<float> a,
        ReadOnlySpan<float> b, ReadOnlySpan<float> c, Span<float> y, CancellationToken ct)
    {
        var shape = n.Inputs[0].Shape;
        int channels = n.Shape[1];
        switch (n.Op)
        {
            case Op.Conv when _packed[i] is { } conv:
                conv.Run(cpu, a, c.IsEmpty ? _zeros.AsSpan(0, channels) : c, y,
                    shape[2], shape[3], n.Strides[0], n.Strides[1], i == 0, ct);
                return true;
            case Op.Mul when b.Length == 1 && y.Length % Vector<float>.Count == 0:
                var values = MemoryMarshal.Cast<float, Vector<float>>(a);
                var products = MemoryMarshal.Cast<float, Vector<float>>(y);
                var scale = new Vector<float>(b[0]);
                for (int j = 0; j < products.Length; j++)
                {
                    if ((j & 255) == 0) ct.ThrowIfCancellationRequested();
                    products[j] = values[j] * scale;
                }
                return true;
            case Op.Add when a.Length == b.Length && y.Length % Vector<float>.Count == 0:
                var left = MemoryMarshal.Cast<float, Vector<float>>(a);
                var right = MemoryMarshal.Cast<float, Vector<float>>(b);
                var sums = MemoryMarshal.Cast<float, Vector<float>>(y);
                for (int j = 0; j < sums.Length; j++)
                {
                    if ((j & 255) == 0) ct.ThrowIfCancellationRequested();
                    sums[j] = left[j] + right[j];
                }
                return true;
            case Op.Mul or Op.Add when a.Length != b.Length && a.Length > 1 && b.Length > 1:
                var map = a.Length == y.Length ? a : b;
                var vector = a.Length == y.Length ? b : a;
                var v = MemoryMarshal.Cast<float, Vector<float>>(vector);
                for (int offset = 0; offset < y.Length; offset += channels)
                {
                    if ((offset & 1023) == 0) ct.ThrowIfCancellationRequested();
                    var row = MemoryMarshal.Cast<float, Vector<float>>(map.Slice(offset, channels));
                    var dst = MemoryMarshal.Cast<float, Vector<float>>(y.Slice(offset, channels));
                    for (int j = 0; j < row.Length; j++)
                        dst[j] = n.Op == Op.Add ? row[j] + v[j] : row[j] * v[j];
                    for (int j = row.Length * Vector<float>.Count; j < channels; j++)
                        y[offset + j] = n.Op == Op.Add ? map[offset + j] + vector[j] : map[offset + j] * vector[j];
                }
                return true;
            case Op.GlobalAveragePool:
            case Op.ReduceMean:
                MeanChannels(a, y, n.Op == Op.GlobalAveragePool, ct);
                return true;
            default: return false; // Flat operations, 1x1 maps and the layout-aware pool/normalization.
        }
    }
}
