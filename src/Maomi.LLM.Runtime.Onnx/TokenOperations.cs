using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using K = Maomi.LLM.Runtime.Kernels.Scalar.TensorTransformKernels;

namespace Maomi.LLM.Runtime.Onnx;

internal sealed partial class Compiler
{
    private int _foldedCount;

    // Keep token positions separate from runtime indices. Only small static
    // integer expressions can determine the shape of a compiled session.
    private void Fold(string name, int[] shape, long[] values, Element type = Element.Int64)
    {
        Require(values.Length > 0 && values.Length == K.Count(shape) &&
            (shape.Length <= 1 && values.Length <= 5 || shape is [1, <= 4096]));
        _foldedCount += values.Length;
        Require(_foldedCount <= 65536, "Integer constant budget exceeded.");
        Bind(name, new(shape, Integers: values, Type: type));
    }

    private bool LowerTokens(Instruction n, string name, Attributes attr)
    {
        var args = n.Inputs;
        var x = args[0];
        switch (n.Op)
        {
            case Op.Gather:
                Require(args.Length == 2 && K.Axis(attr.Int("axis", 0), x.Shape.Length) == 0 &&
                    args[1].Type == Element.Int64, "Expected axis-zero Gather with INT64 indices.");
                var indices = args[1];
                if (x.Integers is { } data)
                {
                    Require(x.Type == Element.Int64 && x.Shape.Length == 1 && indices.Type == Element.Int64 &&
                        indices.Shape.Length <= 1 && indices.Integers is { Length: <= 5 },
                        "Expected a bounded static shape index vector.");
                    long[] values = Array.ConvertAll(indices.Integers!, index => data[Row(index, data.Length)]);
                    Fold(name, indices.Shape, values);
                    return true;
                }
                Require(x.Type == Element.Float && x.Shape.Length == 2 && indices.Shape.Length <= 2);
                if (indices.Integers is { } positions)
                {
                    foreach (long position in positions) Row(position, x.Shape[0]);
                    n = new(Op.Gather, [x]) { Indices = positions };
                }
                Emit(n, name, [.. indices.Shape, x.Shape[1]]);
                return true;

            case Op.Cast:
                Require(args.Length == 1);
                var to = (Element)attr.Int("to", -1);
                if (to is Element.Int32 or Element.Int64)
                {
                    Require(x.Type is Element.Int32 or Element.Int64 && x.Integers is { Length: <= 5 });
                    if (to == Element.Int32) Require(x.Integers!.All(v => v is >= int.MinValue and <= int.MaxValue));
                    Fold(name, x.Shape, x.Integers!, to);
                    return true;
                }
                Require(to is Element.Float or Element.Bool);
                if (x.Integers is { } numbers)
                {
                    Require(to == Element.Float && numbers.Length <= 5);
                    float[] values = Array.ConvertAll(numbers, static v => (float)v);
                    Add(name, x.Shape, TensorSource.Constant, MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
                }
                else Emit(n, name, x.Shape, view: to == x.Type, type: to);
                return true;

            case Op.ConstantOfShape:
                Require(args.Length == 1);
                var shape = Ints(x);
                Require(shape.Length is >= 1 and <= 5 && shape.All(v => v is >= 1 and <= 4096));
                var tensor = attr.Tensor("value");
                tensor.Only(1, 2, 4, 7, 8, 9);
                var dimensions = shape.Select(i => checked((int)i)).ToArray();
                Require(tensor.Integers(1) is [1]);
                if (tensor.Int(2) == (int)Element.Int64)
                {
                    Require(shape.Length == 1 && tensor.Has(9) != tensor.Has(7));
                    var fills = tensor.Has(9) ? ReadLongs(tensor.Bytes(9), 1) : tensor.Integers(7, 1);
                    Require(fills.Length == 1);
                    Fold(name, dimensions, Enumerable.Repeat(fills[0], dimensions[0]).ToArray());
                }
                else
                {
                    Require(tensor.Int(2) == (int)Element.Float && tensor.Has(9) != tensor.Has(4));
                    float fill;
                    if (tensor.Has(9))
                    {
                        var raw = MemoryMarshal.Cast<byte, float>(tensor.Bytes(9).Span);
                        Require(raw.Length == 1, "Expected one FP32 ConstantOfShape value.");
                        fill = raw[0];
                    }
                    else
                    {
                        var fills = tensor.Floats(4, 1);
                        Require(fills.Length == 1, "Expected one FP32 ConstantOfShape value.");
                        fill = fills[0];
                    }
                    Require(float.IsFinite(fill));
                    int count = K.Count(dimensions);
                    Require(count <= 1048576, "FP32 ConstantOfShape exceeds the 4 MiB element budget.");
                    var values = new float[count];
                    if (fill != 0) Array.Fill(values, fill);
                    Add(name, dimensions, TensorSource.Constant, MemoryMarshal.AsBytes(values.AsSpan()).ToArray());
                }
                return true;

            case Op.Add or Op.Sub or Op.Mul or Op.Div when x.Integers != null:
            case Op.Equal:
            case Op.Where when x.Integers != null:
                Require(args.Length == (n.Op == Op.Where ? 3 : 2) &&
                    args.All(v => v.Integers != null && v.Shape.Length <= 1));
                Require(x.Type == (n.Op == Op.Where ? Element.Bool : Element.Int64) &&
                    args.Skip(1).All(v => v.Type == Element.Int64));
                int[] target = args.Select(v => v.Shape).Aggregate(Broadcast);
                var folded = new long[K.Count(target)];
                for (int i = 0; i < folded.Length; i++)
                {
                    long a = At(x, i), b = At(args[1], i);
                    if (n.Op == Op.Div && b == 0)
                        throw new InvalidDataException("Static integer division by zero.");
                    folded[i] = n.Op switch
                    {
                        Op.Add => checked(a + b),
                        Op.Sub => checked(a - b),
                        Op.Mul => checked(a * b),
                        Op.Div => checked(a / b),
                        Op.Equal => a == b ? 1 : 0,
                        _ => a != 0 ? b : At(args[2], i)
                    };
                }
                Fold(name, target, folded, n.Op == Op.Equal ? Element.Bool : Element.Int64);
                return true;

            case Op.Expand:
                Require(args.Length == 2 && x.Slot >= 0);
                var requested = Ints(args[1]).Select(v => checked((int)v)).ToArray();
                Require(requested.All(v => v > 0));
                var expanded = Broadcast(x.Shape, requested);
                // Attention masks keep their final contiguous sequence axis.
                Require(x.Shape.Length == 4 && expanded.Length == 4 && x.Shape[1] == 1 && x.Shape[2] == 1 &&
                    expanded[0] == x.Shape[0] && expanded[1] == 1 && expanded[3] == x.Shape[3]);
                Emit(new(Op.Expand, [x]), name, expanded, type: x.Type);
                return true;

            case Op.Where:
                Require(args.Length == 3 && x.Type == Element.Bool && args[1].Type == Element.Float &&
                    args[2].Type == Element.Float && K.Count(args[1].Shape) == 1 &&
                    args[1].Shape.Length <= x.Shape.Length && args[2].Shape.SequenceEqual(x.Shape));
                Emit(n, name, x.Shape);
                return true;

            default: return false;
        }

        static long At(Value v, int i) => v.Integers![v.Integers.Length == 1 ? 0 : i];
    }

    internal static int Row(long index, int rows)
    {
        if (index < -rows || index >= rows) throw new InvalidDataException("Gather index outside the embedding table.");
        return (int)(index < 0 ? index + rows : index);
    }
}

internal sealed partial class CompiledGraph
{
    private static void Gather(Instruction n, ReadOnlySpan<float> table, ReadOnlySpan<float> indices,
        Span<float> output, CancellationToken ct)
    {
        int rows = n.Inputs[0].Shape[0], width = n.Inputs[0].Shape[1];
        var ids = MemoryMarshal.Cast<float, int>(indices);
        for (int i = 0; i < output.Length / width; i++)
        {
            ct.ThrowIfCancellationRequested();
            int row = Compiler.Row(n.Indices == null ? ids[i] : n.Indices[i], rows);
            table.Slice(row * width, width).CopyTo(output.Slice(i * width, width));
        }
    }

    private static void Cast(Instruction n, ReadOnlySpan<float> source, Span<float> dest, CancellationToken ct)
    {
        var ints = MemoryMarshal.Cast<float, int>(source);
        for (int i = 0; i < dest.Length; i++)
        {
            if ((i & 1023) == 0) ct.ThrowIfCancellationRequested();
            float v = n.Inputs[0].Type == Element.Int64 ? ints[i] : source[i];
            dest[i] = n.Type == Element.Bool ? (v == 0 ? 0 : 1) : v;
        }
    }
}
