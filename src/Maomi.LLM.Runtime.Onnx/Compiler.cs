using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Execution;
using K = Maomi.LLM.Runtime.Kernels.Scalar.TensorTransformKernels;

namespace Maomi.LLM.Runtime.Onnx;

internal enum Element { Float = 1, Int32 = 6, Int64 = 7, Bool = 9 }
internal sealed record Value(int[] Shape, int Slot = -1, long[]? Integers = null, Element Type = Element.Float);

internal sealed class Attributes
{
    private readonly Dictionary<string, Proto> _fields = new(StringComparer.Ordinal);

    internal Attributes(Proto node)
    {
        foreach (var raw in node.Many(5))
        {
            var a = new Proto(raw);
            if (!_fields.TryAdd(a.Text(1), a)) throw new InvalidDataException("Duplicate attribute.");
        }
    }

    private Proto? Take(string key, int kind, int field)
    {
        if (!_fields.Remove(key, out var attr)) return null;
        attr.Only(1, 13, 20, field);
        if (attr.Int(20) != kind) throw new InvalidDataException($"Wrong attribute type for {key}.");
        return attr;
    }

    internal Proto Tensor(string key) => new(Take(key, 4, 5)?.Bytes(5)
        ?? throw new NotSupportedException("Expected a tensor-valued Constant."));

    internal string Text(string key, string fallback) => Take(key, 3, 4)?.Text(4) ?? fallback;
    internal int Int(string key, int fallback) => checked((int)(Take(key, 2, 3)?.Int(3) ?? fallback));
    internal bool Flag(string key, bool fallback = false) => Int(key, fallback ? 1 : 0) switch
    {
        0 => false, 1 => true, _ => throw new InvalidDataException($"Invalid flag {key}.")
    };
    internal float Float(string key, float fallback)
    {
        float result = Take(key, 1, 2)?.Float(2) ?? fallback;
        return float.IsFinite(result) ? result : throw new InvalidDataException($"Non-finite attribute {key}.");
    }
    internal int[] List(string key, int[] fallback) =>
        Take(key, 7, 8)?.Integers(8).Select(i => checked((int)i)).ToArray() ?? fallback;
    internal void Finish()
    {
        if (_fields.Count != 0) throw new NotSupportedException($"Unsupported attribute {_fields.Keys.First()}.");
    }
}

internal sealed partial class Compiler(int opset)
{
    private readonly Dictionary<string, Value> _values = new(StringComparer.Ordinal);
    private readonly List<GraphTensor> _slots = [];
    private readonly List<ReadOnlyMemory<byte>> _weights = [];
    private readonly List<Instruction> _code = [];
    private readonly List<GraphStep> _steps = [];
    private readonly Dictionary<string, int> _dimensions = new(StringComparer.Ordinal);
    private int _nameBytes;

    private static void Require(bool condition, string reason = "Invalid tensor geometry.")
    {
        if (!condition) throw new InvalidDataException(reason);
    }

    internal static (Proto Graph, int Version) Parse(byte[] image)
    {
        var model = new Proto(image);
        model.Only(1, 2, 3, 4, 5, 6, 7, 8, 14);
        if (model.Int(1) is < 4 or > 10) throw new NotSupportedException("ONNX IR versions 4 to 10 supported.");
        var import = new Proto(model.Bytes(8));
        import.Only(1, 2);
        int version = checked((int)import.Int(2));
        if (import.Has(1) && import.Text(1) != "" || version is < 11 or > 17)
            throw new NotSupportedException("Expected one default-domain opset in 11..17.");
        var graph = new Proto(model.Bytes(7), 8192);
        graph.Only(1, 2, 5, 10, 11, 12, 13, 16);
        return (graph, version);
    }

    internal static string[] TokenInputs(byte[] image)
    {
        try { return ReadTokenInputs(Parse(image).Graph); }
        catch (Exception e) when (e is ArgumentException or OverflowException)
        {
            throw new InvalidDataException("Malformed ONNX input declaration.", e);
        }
    }

    private static string[] ReadTokenInputs(Proto graph)
    {
        var names = new List<string>();
        foreach (var raw in graph.Many(11))
        {
            var info = new Proto(raw);
            var tensor = new Proto(new Proto(info.Bytes(2)).Bytes(1));
            string name = info.Text(1);
            Require(names.Count < 16 && !string.IsNullOrWhiteSpace(name) && !names.Contains(name), "Invalid token feed names.");
            if (tensor.Int(1) != (int)Element.Int64 || new Proto(tensor.Bytes(2), 5).Many(1).Count() != 2)
                throw new NotSupportedException("Expected rank-two INT64 inputs.");
            names.Add(name);
        }
        Require(names.Count > 0, "Missing token inputs.");
        return names.ToArray();
    }

    internal static CompiledGraph Compile(byte[] image, ReadOnlySpan<int> inputShape, CancellationToken ct, bool tokens = false, bool fastTokens = false,
        Func<string, int[], ReadOnlyMemory<byte>>? bindWeight = null)
    {
        try
        {
            var (graph, version) = Parse(image);
            return new Compiler(version).Build(graph, inputShape, ct, tokens, fastTokens, bindWeight);
        }
        catch (Exception e) when (e is ArgumentException or OverflowException or IndexOutOfRangeException)
        {
            throw new InvalidDataException("Malformed ONNX graph or shape.", e);
        }
    }

    private CompiledGraph Build(Proto graph, ReadOnlySpan<int> shape, CancellationToken ct, bool tokens, bool fastTokens, Func<string, int[], ReadOnlyMemory<byte>>? bindWeight)
    {
        if (tokens)
        {
            foreach (var raw in graph.Many(11))
            {
                var input = new Proto(raw);
                Add(input.Text(1), CheckType(input, shape, expected: Element.Int64), TensorSource.Input, type: Element.Int64);
            }
        }
        else
        {
            var input = new Proto(graph.Bytes(11));
            Add(input.Text(1), CheckType(input, shape), TensorSource.Input);
        }
        foreach (var raw in graph.Many(5))
        {
            ct.ThrowIfCancellationRequested();
            Initializer(new Proto(raw), bindWeight: bindWeight);
        }
        int index = 0;
        foreach (var raw in graph.Many(1))
        {
            ct.ThrowIfCancellationRequested();
            Require(++index <= 2048, "Too many nodes.");
            var node = new Proto(raw);
            node.Only(1, 2, 3, 4, 5, 6, 7, 9);
            if (node.Has(7) && node.Text(7) != "") throw new NotSupportedException("Custom ONNX domains are unsupported.");
            string op = node.Text(4);
            var outputs = node.Many(2).Select(Proto.Decode).ToArray();
            Require(outputs.Length is >= 1 and <= 3, "Invalid output count.");
            Require(op is "LSTM" or "Split" || outputs.Length == 1,
                "Multiple outputs are only supported for LSTM and Split.");
            string name = outputs[0];
            var inputs = node.Many(1).Select(Proto.Decode).ToArray();
            var args = inputs.Select(input => input.Length == 0 && op == "Resize" ? new Value([0])
                : input.Length == 0 && op == "LSTM" ? new Value([])
                : Resolve(input)).ToArray();
            for (int i = 0; i < args.Length; i++)
                if (args[i].Shape is [0] && args[i].Type == Element.Float && op != "LSTM")
                    Require(op == "Resize" && i == 1, "An empty ROI is only supported for Resize.");
            var attrs = new Attributes(node);
            try
            {
                if (op == "Constant")
                {
                    Require(args.Length == 0);
                    Initializer(attrs.Tensor("value"), name);
                }
                else if (op == "Split")
                    LowerSplit(outputs, args, attrs);
                else Lower(op, name, args, attrs);
                attrs.Finish();
            }
            catch (Exception e) when (e is InvalidDataException or NotSupportedException)
            {
                string message = $"Node {index} ({op}, {name}): {e.Message}";
                if (e is NotSupportedException) throw new NotSupportedException(message, e);
                throw new InvalidDataException(message, e);
            }
        }
        var output = new Proto(graph.Bytes(12));
        Value value = Resolve(output.Text(1));
        Require(value.Slot >= 0 && value.Type == Element.Float, "Expected FP32 output.");
        CheckType(output, value.Shape, true);
        if (tokens && fastTokens) FuseTokenAttention(value.Slot);
        var plan = TensorGraph.Compile(_slots, _steps, value.Slot, ct);
        return new(plan, opset, _code.ToArray(), _weights.ToArray());
    }

    private int[] CheckType(Proto info, ReadOnlySpan<int> binding, bool isOutput = false, Element expected = Element.Float)
    {
        var type = new Proto(info.Bytes(2));
        type.Only(1, 6);
        var tensor = new Proto(type.Bytes(1));
        tensor.Only(1, 2);
        if (tensor.Int(1) != (int)expected) throw new NotSupportedException($"Expected {expected} tensor.");
        var dims = new Proto(tensor.Bytes(2), 5).Many(1).ToArray();
        bool bound = isOutput || !binding.IsEmpty;
        if (bound) Require(dims.Length == binding.Length, "ONNX rank mismatch.");
        int[] shape = new int[dims.Length];
        for (int i = 0; i < dims.Length; i++)
        {
            var d = new Proto(dims[i]);
            d.Only(1, 2, 3);
            Require(!d.Has(1) || !d.Has(2));
            // Legacy Paddle exports use -1 and repeated "?" for independent unknown axes.
            int declared = d.Has(1) ? checked((int)d.Int(1)) : -1;
            if (declared == -1 && !bound) throw new NotSupportedException("Bind dynamic axes with an explicit input shape.");
            int n = declared == -1 ? binding[i] : declared;
            Require(n > 0 && (!bound || n == binding[i]), "Declared dimensions disagree with bound or inferred dimensions.");
            if (d.Has(2))
            {
                string symbol = d.Text(2);
                if (symbol.Length > 0 && symbol != "?") Require(_dimensions.TryAdd(symbol, n) || _dimensions[symbol] == n, "Inconsistent symbolic axis.");
            }
            shape[i] = n;
        }
        return shape;
    }

    private void Initializer(Proto tensor, string? outputName = null, Func<string, int[], ReadOnlyMemory<byte>>? bindWeight = null)
    {
        tensor.Only(1, 2, 4, 7, 8, 9, 12, 14, 16);
        if (tensor.Has(14) && tensor.Int(14) != 0) throw new NotSupportedException("External tensor data is unsupported.");
        int[] shape = tensor.Integers(1).Select(d => checked((int)d)).ToArray();
        int count = K.Count(shape);
        string name = outputName ?? tensor.Text(8);
        // Only trusted, embedded graph templates supply a binder. Ordinary files must be self-contained.
        if (bindWeight != null && tensor.Int(2) == 1 && !tensor.Has(4) && !tensor.Has(7) && !tensor.Has(9))
        {
            var bytes = bindWeight(name, shape);
            Require(count > 0 && bytes.Length == checked(count * sizeof(float)), "Invalid bound FP32 tensor.");
            Add(name, shape, TensorSource.Constant, bytes);
            return;
        }
        // An empty FP32 initializer is permitted only as the unused ROI of Resize.
        if (shape is [0] && tensor.Int(2) == 1 && !tensor.Has(4) && !tensor.Has(7) &&
            (!tensor.Has(9) || tensor.Bytes(9).IsEmpty))
        {
            Bind(name, new Value(shape));
            return;
        }
        Require(count > 0 && (tensor.Has(9) ? 1 : 0) + (tensor.Has(4) ? 1 : 0) + (tensor.Has(7) ? 1 : 0) == 1,
            "Expected one nonempty initializer payload.");
        switch (tensor.Int(2))
        {
            case 1:
                var data = tensor.Bytes(tensor.Has(9) ? 9 : 4);
                Require(data.Length == checked(count * sizeof(float)), "FP32 initializer size mismatch.");
                Add(name, shape, TensorSource.Constant, data);
                break;
            case 6:
                Require(count <= 5 && shape.Length <= 1 && tensor.Has(9), "Expected a short raw INT32 shape tensor.");
                var raw = tensor.Bytes(9);
                Require(raw.Length == count * sizeof(int), "INT32 initializer size mismatch.");
                long[] dims = new long[count];
                var ints = MemoryMarshal.Cast<byte, int>(raw.Span);
                for (int i = 0; i < count; i++) dims[i] = ints[i];
                Fold(name, shape, dims, Element.Int32);
                break;
            case 7:
                Require((count <= 5 && shape.Length <= 1 || shape is [1, <= 4096]) && !tensor.Has(4), "Expected an INT64 shape or position tensor.");
                long[] numbers = tensor.Has(9) ? ReadLongs(tensor.Bytes(9), count) : tensor.Integers(7, count);
                Require(numbers.Length == count);
                Fold(name, shape, numbers);
                break;
            default: throw new NotSupportedException("Expected FP32 weights or supported INT32/INT64 constants.");
        }
    }

    private static long[] ReadLongs(ReadOnlyMemory<byte> data, int count)
    {
        Require(data.Length == count * sizeof(long), "INT64 initializer size mismatch.");
        return MemoryMarshal.Cast<byte, long>(data.Span).ToArray();
    }

    private Value Resolve(string name) => _values.TryGetValue(name, out var v)
        ? v : throw new InvalidDataException($"Unbound or forward input '{name}'.");

    private void Bind(string name, Value value)
    {
        _nameBytes += name.Length * 2;
        Require(_values.Count < 4096 && _nameBytes <= 1048576, "Too many values or name bytes.");
        Require(!string.IsNullOrWhiteSpace(name) && _values.TryAdd(name, value), "Duplicate or empty value name.");
    }

    private int Add(string name, int[] shape, TensorSource source, ReadOnlyMemory<byte> data = default, Element type = Element.Float)
    {
        int id = _slots.Count;
        Require(K.Count(shape) > 0, "Empty tensors are unsupported.");
        Bind(name, new(shape, id, Type: type));
        _slots.Add(new GraphTensor(name, shape, source));
        _weights.Add(data);
        return id;
    }
}
