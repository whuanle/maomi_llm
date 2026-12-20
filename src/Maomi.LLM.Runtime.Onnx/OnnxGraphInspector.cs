namespace Maomi.LLM.Runtime.Onnx;

internal sealed record OnnxGraphSignature(
    int Opset,
    string InputName,
    int InputElementType,
    int[] InputShape,
    string OutputName,
    int OutputElementType,
    int[] OutputShape);

internal static class OnnxGraphInspector
{
    internal static OnnxGraphSignature Inspect(byte[] image, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(image);
        cancellationToken.ThrowIfCancellationRequested();
        try
        {
            var (graph, opset) = Compiler.Parse(image);
            (string Name, int ElementType, int[] Shape) input = ReadTensor(graph, 11, "input");
            (string Name, int ElementType, int[] Shape) output = ReadTensor(graph, 12, "output");
            cancellationToken.ThrowIfCancellationRequested();
            return new(opset, input.Name, input.ElementType, input.Shape,
                output.Name, output.ElementType, output.Shape);
        }
        catch (Exception error) when (error is ArgumentException or OverflowException or IndexOutOfRangeException)
        {
            throw new InvalidDataException("Malformed ONNX graph signature.", error);
        }
    }

    private static (string Name, int ElementType, int[] Shape) ReadTensor(
        Proto graph, int field, string description)
    {
        ReadOnlyMemory<byte>[] tensors = graph.Many(field).ToArray();
        if (tensors.Length != 1)
            throw new InvalidDataException($"ONNX graph must contain exactly one {description} tensor.");
        var info = new Proto(tensors[0]);
        string name = info.Text(1);
        if (string.IsNullOrWhiteSpace(name))
            throw new InvalidDataException($"ONNX {description} tensor name must be nonblank.");
        var type = new Proto(info.Bytes(2));
        var tensor = new Proto(type.Bytes(1));
        int elementType = checked((int)tensor.Int(1));
        var shape = new Proto(tensor.Bytes(2), 64);
        var dimensions = new List<int>();
        foreach (ReadOnlyMemory<byte> raw in shape.Many(1))
        {
            var dimension = new Proto(raw, 4);
            if (dimension.Has(2) || !dimension.Has(1))
                throw new NotSupportedException($"ONNX {description} tensor dimensions must be static.");
            int value = checked((int)dimension.Int(1));
            if (value <= 0)
                throw new InvalidDataException($"ONNX {description} tensor dimensions must be positive.");
            dimensions.Add(value);
        }
        return (name, elementType, dimensions.ToArray());
    }
}
