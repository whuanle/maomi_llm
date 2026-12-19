using Maomi.LLM.Runtime.Execution;
using K = Maomi.LLM.Runtime.Kernels.Scalar.TensorTransformKernels;

namespace Maomi.LLM.Runtime.Onnx;

internal enum Op
{
    Gather, Cast, Expand, Where, Equal, ConstantOfShape,
    Identity, Reshape, Flatten, Squeeze, Unsqueeze, Shape, Transpose, Slice, Concat,
    Add, Sub, Mul, Div, Pow, Relu, Clip, HardSigmoid, HardSwish, Sigmoid, Sqrt, Erf, Softmax,
    Gemm, MatMul, Resize, ConvTranspose, Conv, BatchNormalization, MaxPool, AveragePool, GlobalAveragePool, ReduceMean,
    LSTM, AttentionScratch, TokenAttention
}

internal sealed class Instruction(Op op, Value[] inputs)
{
    internal readonly Op Op = op;
    internal readonly Value[] Inputs = inputs;
    internal int Output, Axis, Groups;
    internal int Direction, HiddenSize, Bias = -1, InitialH = -1, InitialC = -1;
    internal Element Type;
    internal long[]? Indices;
    internal float Alpha, Beta;
    internal bool TransA, TransB, Keep;
    internal int[] Shape = [], Axes = [], Kernel = [], Strides = [], Pads = [], Dilations = [];
    internal long[] Steps = [];
    internal bool FlattenSoftmax;
}

internal sealed partial class Compiler
{
    private static int[] Broadcast(int[] left, int[] right)
    {
        int[] result = new int[Math.Max(left.Length, right.Length)];
        for (int i = 1; i <= result.Length; i++)
        {
            int a = i <= left.Length ? left[^i] : 1, b = i <= right.Length ? right[^i] : 1;
            Require(a == b || a == 1 || b == 1, "Incompatible broadcast.");
            result[^i] = Math.Max(a, b);
        }
        return result;
    }

    private static long[] Ints(Value v) => v.Type == Element.Int64 && v.Shape.Length == 1 && v.Integers is { } data
        ? data : throw new NotSupportedException("Expected a constant INT64 vector.");

    private static int[] Axes(int[] values, int rank)
    {
        int[] axes = values.Select(i => K.Axis(i, rank)).ToArray();
        Require(axes.Distinct().Count() == axes.Length, "Repeated axis.");
        return axes;
    }

    private void LowerSplit(string[] outputs, Value[] args, Attributes attr)
    {
        Require(args.Length is 1 or 2 && args[0].Type == Element.Float,
            "Split requires one FP32 input and optional INT64 sizes.");
        Require(outputs.Length is 2 or 3, "Split requires two or three outputs.");
        var input = args[0];
        int axis = K.Axis(attr.Int("axis", 0), input.Shape.Length);
        int[] declared = attr.List("split", []);
        int[] sizes;
        if (args.Length == 2)
        {
            Require(declared.Length == 0 && args[1].Type == Element.Int64,
                "Split sizes must be supplied once as an INT64 input.");
            sizes = Ints(args[1]).Select(size => checked((int)size)).ToArray();
        }
        else if (declared.Length > 0)
            sizes = declared;
        else
        {
            Require(input.Shape[axis] % outputs.Length == 0, "Split requires equal integer parts.");
            sizes = Enumerable.Repeat(input.Shape[axis] / outputs.Length, outputs.Length).ToArray();
        }

        Require(sizes.Length == outputs.Length && sizes.All(size => size > 0) &&
                (long)sizes.Sum(size => (long)size) == input.Shape[axis],
            "Split sizes must be positive and sum to the input axis.");

        int offset = 0;
        for (int index = 0; index < outputs.Length; index++)
        {
            int[] shape = input.Shape.ToArray();
            shape[axis] = sizes[index];
            int[] starts = new int[input.Shape.Length];
            starts[axis] = offset;
            long[] steps = Enumerable.Repeat(1L, input.Shape.Length).ToArray();
            Emit(new Instruction(Op.Slice, [input]) { Axes = starts, Steps = steps }, outputs[index], shape);
            offset = checked(offset + sizes[index]);
        }
    }

    private void Lower(string operation, string name, Value[] args, Attributes attr)
    {
        if (!Enum.TryParse<Op>(operation, false, out var op) || !Enum.IsDefined(op) || op.ToString() != operation)
            throw new NotSupportedException("Unsupported operator.");
        int count = args.Length;
        Require(count is >= 1 and <= 16, "Input count out of range.");
        var x = args[0];
        var a = x.Shape;
        var b = count >= 2 ? args[1].Shape : Array.Empty<int>();
        var n = new Instruction(op, args);
        int[] y = a;
        long[]? folded = null;
        bool view = false;
        int rank = a.Length;
        if (LowerTokens(n, name, attr)) return;
        if (op is not (Op.Shape or Op.Reshape or Op.Identity or Op.Flatten or Op.Squeeze or Op.Unsqueeze or Op.Slice or Op.Concat))
            Require(args.All(v => v.Type == Element.Float), "Expected floating point operands.");
        switch (op)
        {
            case Op.Shape:
                Require(count == 1 && rank > 0);
                y = [rank];
                folded = a.Select(d => (long)d).ToArray();
                break;
            case Op.Identity:
                Require(count == 1);
                view = true;
                break;
            case Op.Squeeze:
            case Op.Unsqueeze:
                bool insert = op == Op.Unsqueeze;
                Require(count == 1 || opset >= 13 && count == 2);
                var axes = opset >= 13
                    ? count == 2 ? Ints(args[1]).Select(i => checked((int)i)).ToArray() : []
                    : attr.List("axes", []);
                if (insert)
                {
                    Require(axes.Length > 0 && rank + axes.Length <= 5);
                    axes = Axes(axes, rank + axes.Length);
                    y = new int[rank + axes.Length];
                    for (int i = 0, j = 0; i < y.Length; i++) y[i] = axes.Contains(i) ? 1 : a[j++];
                }
                else
                {
                    if (axes.Length == 0) axes = Enumerable.Range(0, rank).Where(i => a[i] == 1).ToArray();
                    Require(axes.Length <= rank);
                    y = new int[rank - axes.Length];
                    K.SqueezeShape(a, axes, y);
                }
                view = true;
                break;
            case Op.Reshape:
                Require(count == 2 && (opset < 14 || !attr.Flag("allowzero")));
                y = new int[Ints(args[1]).Length];
                K.ReshapeShape(a, Ints(args[1]), y);
                view = true;
                break;
            case Op.Flatten:
                Require(count == 1);
                int split = attr.Int("axis", 1);
                if (split < 0) split += rank;
                Require(split >= 0 && split <= rank);
                y = [K.Count(a[..split]), K.Count(a[split..])];
                view = true;
                break;
            case Op.Transpose:
                Require(count == 1);
                n.Axes = attr.List("perm", Enumerable.Range(0, rank).Reverse().ToArray());
                Require(n.Axes.Length == rank && n.Axes.All(i => i >= 0));
                y = Axes(n.Axes, rank).Select(i => a[i]).ToArray();
                break;
            case Op.Slice:
                Require(count is >= 3 and <= 5);
                var starts = Ints(args[1]);
                var dims = count >= 4 ? Ints(args[3]) : Enumerable.Range(0, starts.Length).Select(i => (long)i).ToArray();
                var steps = count >= 5 ? Ints(args[4]) : Enumerable.Repeat(1L, starts.Length).ToArray();
                // Core implements positive step slicing and ONNX sentinel normalization.
                if (steps.Any(i => i <= 0)) throw new NotSupportedException("Only positive slice steps supported.");
                y = new int[rank];
                n.Axes = new int[rank];
                n.Steps = new long[rank];
                K.SliceParameters(a, starts, Ints(args[2]), dims, steps, n.Axes, n.Steps, y);
                if (x.Integers != null)
                {
                    Require(rank == 1 || a is [1, _] && y[0] == 1);
                    folded = Enumerable.Range(0, y[^1]).Select(i => x.Integers[checked(n.Axes[^1] + i * n.Steps[^1])]).ToArray();
                }
                break;
            case Op.Concat:
                Require(args.All(v => v.Type == x.Type) && (x.Type == Element.Float || x.Integers != null));
                n.Axis = K.Axis(attr.Int("axis", int.MaxValue), rank);
                y = a.ToArray();
                y[n.Axis] = 0;
                foreach (var v in args)
                {
                    Require(v.Shape.Length == rank);
                    for (int i = 0; i < rank; i++) if (i != n.Axis) Require(v.Shape[i] == a[i]);
                    y[n.Axis] = checked(y[n.Axis] + v.Shape[n.Axis]);
                }
                if (x.Integers != null)
                {
                    Require(rank == 1 && y[0] <= 5);
                    folded = args.SelectMany(Ints).ToArray();
                }
                break;
            case Op.Add: case Op.Sub: case Op.Mul: case Op.Div: case Op.Pow:
                Require(count == 2);
                y = Broadcast(a, b);
                break;
            case Op.Erf: case Op.HardSwish: case Op.Relu: case Op.Sigmoid: case Op.Sqrt:
                Require(count == 1);
                break;
            case Op.Clip:
                Require(count == 3 && b.Length == 0 && args[2].Shape.Length == 0, "Clip requires scalar min and max.");
                break;
            case Op.HardSigmoid:
                Require(count == 1);
                n.Alpha = attr.Float("alpha", .2f);
                n.Beta = attr.Float("beta", .5f);
                break;
            case Op.Softmax:
                Require(count == 1);
                n.Axis = K.Axis(attr.Int("axis", opset >= 13 ? -1 : 1), rank);
                n.FlattenSoftmax = opset < 13;
                break;
            case Op.ReduceMean:
                Require(count == 1);
                n.Axes = Axes(attr.List("axes", []), rank);
                if (n.Axes.Length == 0) n.Axes = Enumerable.Range(0, rank).ToArray();
                n.Keep = attr.Flag("keepdims", true);
                y = Enumerable.Range(0, rank).Where(i => n.Keep || !n.Axes.Contains(i))
                    .Select(i => n.Axes.Contains(i) ? 1 : a[i]).ToArray();
                break;
            case Op.MatMul:
                Require(count == 2 && rank >= 2 && b.Length >= 2 && a[^1] == b[^2]);
                y = [.. Broadcast(a[..^2], b[..^2]), a[^2], b[^1]];
                break;
            case Op.Gemm:
                Require(count is 2 or 3 && rank == 2 && b.Length == 2);
                n.TransA = attr.Flag("transA");
                n.TransB = attr.Flag("transB");
                n.Alpha = attr.Float("alpha", 1);
                n.Beta = attr.Float("beta", 1);
                Require(a[n.TransA ? 0 : 1] == b[n.TransB ? 1 : 0]);
                y = [a[n.TransA ? 1 : 0], b[n.TransB ? 0 : 1]];
                if (count == 3) Require(Broadcast(y, args[2].Shape).SequenceEqual(y));
                break;
            case Op.LSTM:
                Require(count is >= 3 and <= 8 && rank == 3 && b.Length == 3 && args[2].Shape.Length == 3);
                n.Direction = attr.Text("direction", "forward") switch
                {
                    "forward" => 0,
                    "reverse" => 1,
                    "bidirectional" => 2,
                    _ => throw new NotSupportedException("Unsupported LSTM direction.")
                };
                n.HiddenSize = attr.Int("hidden_size", 0);
                int directions = n.Direction == 2 ? 2 : 1;
                Require(n.HiddenSize is >= 1 and <= 256 &&
                    b.SequenceEqual([directions, 4 * n.HiddenSize, a[2]]) &&
                    args[2].Shape.SequenceEqual([directions, 4 * n.HiddenSize, n.HiddenSize]));
                Require(attr.Flag("input_forget") == false, "Coupled input/forget gates are unsupported.");
                Require(count < 5 || count >= 5 && args[4].Slot < 0, "LSTM sequence_lens are unsupported.");
                if (count >= 4 && args[3].Shape.Length != 0)
                    Require(args[3].Shape.SequenceEqual([directions, 8 * n.HiddenSize]));
                if (count >= 6 && args[5].Shape.Length != 0)
                    Require(args[5].Shape.SequenceEqual([directions, a[1], n.HiddenSize]));
                if (count >= 7 && args[6].Shape.Length != 0)
                    Require(args[6].Shape.SequenceEqual([directions, a[1], n.HiddenSize]));
                if (count == 8) Require(args[7].Slot < 0, "Peephole connections are unsupported.");
                var lstmInputs = new List<Value> { x, args[1], args[2] };
                if (count >= 4 && args[3].Shape.Length != 0)
                {
                    n.Bias = lstmInputs.Count;
                    lstmInputs.Add(args[3]);
                }
                if (count >= 6 && args[5].Shape.Length != 0)
                {
                    n.InitialH = lstmInputs.Count;
                    lstmInputs.Add(args[5]);
                }
                if (count >= 7 && args[6].Shape.Length != 0)
                {
                    n.InitialC = lstmInputs.Count;
                    lstmInputs.Add(args[6]);
                }
                n = new Instruction(Op.LSTM, lstmInputs.ToArray())
                {
                    Direction = n.Direction,
                    HiddenSize = n.HiddenSize,
                    Bias = n.Bias,
                    InitialH = n.InitialH,
                    InitialC = n.InitialC
                };
                y = [a[0], directions, a[1], n.HiddenSize];
                break;
            case Op.Resize:
                Require(count == 3 && rank == 4 && args[1].Shape is [0] &&
                    args[2].Shape is [4] && args[2].Slot >= 0 && _weights[args[2].Slot].Length == 16);
                Require(attr.Text("mode", "nearest") == "nearest" &&
                    attr.Text("coordinate_transformation_mode", "half_pixel") == "asymmetric" &&
                    attr.Text("nearest_mode", "round_prefer_floor") == "floor", "Unsupported Resize mode.");
                Require(attr.Float("cubic_coeff_a", -0.75f) == -0.75f,
                    "Unsupported Resize cubic coefficient.");
                var scales = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(_weights[args[2].Slot].Span);
                Require(scales[0] == 1 && scales[1] == 1 && scales[2] == scales[3] &&
                    scales[2] is >= 1 and <= 16 && scales[2] == (int)scales[2], "Expected integral spatial upsampling.");
                n = new Instruction(op, [x]) { Axis = (int)scales[2] };
                y = [a[0], a[1], checked(a[2] * n.Axis), checked(a[3] * n.Axis)];
                break;
            case Op.ConvTranspose:
                Require(count == 2 && rank == 4 && b is [_, _, 2, 2] && b[0] == a[1] &&
                    attr.Int("group", 1) == 1 && attr.List("kernel_shape", b[2..]) is [2, 2] &&
                    attr.List("strides", [1, 1]) is [2, 2] && attr.List("dilations", [1, 1]) is [1, 1] &&
                    attr.List("pads", [0, 0, 0, 0]) is [0, 0, 0, 0], "Expected non-overlapping 2x2 transposed convolution.");
                y = [a[0], b[1], checked(a[2] * 2), checked(a[3] * 2)];
                break;
            case Op.Conv:
                Require(count is 2 or 3 && rank == 4 && b.Length == 4);
                n.Groups = attr.Int("group", 1);
                Require(n.Groups > 0 && b[0] % n.Groups == 0 && (long)b[1] * n.Groups == a[1]);
                if (count == 3) Require(args[2].Shape is [var bias] && bias == b[0]);
                n.Kernel = attr.List("kernel_shape", b[2..]);
                Require(n.Kernel.SequenceEqual(b[2..]));
                n.Dilations = attr.List("dilations", [1, 1]);
                y = Spatial(n, attr, a, b[0]);
                break;
            case Op.MaxPool:
            case Op.AveragePool:
                Require(count == 1 && rank == 4 && !attr.Flag("ceil_mode"));
                n.Keep = op == Op.AveragePool && attr.Flag("count_include_pad");
                if (op == Op.MaxPool)
                    Require(attr.Int("storage_order", 0) == 0 && attr.List("dilations", [1, 1]) is [1, 1]);
                n.Kernel = attr.List("kernel_shape", []);
                n.Dilations = [1, 1];
                y = Spatial(n, attr, a, a[1]);
                for (int i = 0; i < 4; i++) Require(n.Pads[i] < n.Kernel[i % 2]);
                break;
            case Op.GlobalAveragePool:
                Require(count == 1 && rank == 4);
                y = [a[0], a[1], 1, 1];
                break;
            case Op.BatchNormalization:
                Require(count == 5 && rank >= 2 && (opset < 14 || !attr.Flag("training_mode")));
                Require(args.Skip(1).All(v => v.Shape.Length == 1 && v.Shape[0] == a[1]));
                n.Alpha = attr.Float("epsilon", 1e-5f);
                Require(n.Alpha >= 0);
                _ = attr.Float("momentum", .9f);
                break;
            default: throw new NotSupportedException(operation);
        }

        if (view) folded = x.Integers;
        if (folded != null)
        {
            Fold(name, y, folded, op == Op.Shape ? Element.Int64 : x.Type);
            return;
        }
        if (op == Op.Slice && x.Type != Element.Float) throw new NotSupportedException("Only constant integer slices are supported.");
        if (view || op == Op.Slice) n = TrimShapeInputs(n);
        Emit(n, name, y, view, view ? x.Type : Element.Float);
    }

    private void Emit(Instruction n, string name, int[] y, bool view = false, Element type = Element.Float)
    {
        n.Type = type;
        Require(n.Inputs.All(v => v.Slot >= 0), "Integer values can only parameterize shapes.");
        n.Shape = y;
        n.Output = Add(name, y, TensorSource.Intermediate, type: type);
        bool alias = view && _slots[n.Inputs[0].Slot].Source != TensorSource.Constant;
        _steps.Add(new GraphStep(name, n.Op.ToString(), n.Inputs.Select(v => v.Slot).ToArray(), n.Output, alias));
        _code.Add(n);
    }

    private static Instruction TrimShapeInputs(Instruction n)
        => new(n.Op, [n.Inputs[0]]) { Axes = n.Axes, Steps = n.Steps };

    private static int[] Spatial(Instruction n, Attributes attr, int[] a, int channels)
    {
        n.Strides = attr.List("strides", [1, 1]);
        string padding = attr.Text("auto_pad", "NOTSET");
        n.Pads = padding == "NOTSET" ? attr.List("pads", [0, 0, 0, 0]) : new int[4];
        Require(n.Kernel.Length == 2 && n.Dilations.Length == 2 && n.Strides.Length == 2 && n.Pads.Length == 4);
        if (padding is "SAME_UPPER" or "SAME_LOWER")
        {
            for (int i = 0; i < 2; i++)
            {
                int stride = n.Strides[i], kernel = n.Kernel[i], dilation = n.Dilations[i];
                Require(stride > 0 && kernel > 0 && dilation > 0);
                long effective = (long)(kernel - 1) * dilation + 1;
                int total = checked((int)Math.Max(0, effective - (a[i + 2] - 1) % stride - 1));
                n.Pads[i] = total / 2 + (padding == "SAME_LOWER" ? total % 2 : 0);
                n.Pads[i + 2] = total - n.Pads[i];
            }
        }
        else Require(padding is "NOTSET" or "VALID", "Unsupported auto_pad.");
        int Axis(int i) => CpuKernelDispatch.ConvolutionExtent(a[i + 2], n.Kernel[i], n.Strides[i],
            n.Pads[i], n.Pads[i + 2], n.Dilations[i]);
        return [a[0], channels, Axis(0), Axis(1)];
    }
}
