using System.Text.Json;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed class YoloMeta
{
    internal const int MaximumMetadataBytes = 1024 * 1024;
    internal const int MaximumLabelsBytes = 1024 * 1024;
    internal const int MaximumClassNames = 100_000;
    internal const long MaximumOnnxBytes = 512L * 1024 * 1024;

    private YoloMeta(string onnxName, long onnxBytes, string onnxSha256, int opset, string[] names,
        string inputName, int[] inputShape, string outputName, int[] outputShape)
    {
        OnnxName = onnxName;
        OnnxBytes = onnxBytes;
        OnnxSha256 = onnxSha256;
        Opset = opset;
        Names = names;
        InputName = inputName;
        OutputName = outputName;
        _inputShape = inputShape;
        _outputShape = outputShape;
    }

    private readonly int[] _inputShape;
    private readonly int[] _outputShape;

    internal string OnnxName { get; }
    internal long OnnxBytes { get; }
    internal string OnnxSha256 { get; }
    internal int Opset { get; }
    internal string[] Names { get; }
    internal string InputName { get; }
    internal string OutputName { get; }
    internal ReadOnlySpan<int> InputShape => _inputShape;
    internal ReadOnlySpan<int> OutputShape => _outputShape;

    internal static YoloMeta Parse(ReadOnlyMemory<byte> data, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        try
        {
            using JsonDocument document = JsonDocument.Parse(data, new JsonDocumentOptions { MaxDepth = 8 });
            JsonElement root = document.RootElement;
            ValidateObject(root, "meta.json");
            ValidateUniqueProperties(root, cancellationToken);

            string schema = RequiredString(root, "schema");
            if (!schema.Equals("maomi-yolo-onnx-export-v1", StringComparison.Ordinal))
                throw Invalid("Expected metadata schema 'maomi-yolo-onnx-export-v1'.");

            string task = RequiredString(root, "task");
            if (string.IsNullOrWhiteSpace(task))
                throw Invalid("Metadata task must be a nonblank string.");
            if (!task.Equals("detect", StringComparison.Ordinal))
                throw Invalid($"YOLO task '{task}' is invalid; expected 'detect'.");

            string[] names = ReadNames(Required(root, "names"), cancellationToken);
            JsonElement onnx = RequiredObject(root, "onnx");
            string onnxName = RequiredString(onnx, "name");
            if (string.IsNullOrWhiteSpace(onnxName))
                throw Invalid("ONNX filename must be a nonblank string.");
            if (!onnxName.EndsWith(".onnx", StringComparison.OrdinalIgnoreCase))
                throw Invalid("ONNX filename must end with '.onnx'.");
            long onnxBytes = RequiredInt64(onnx, "bytes");
            if (onnxBytes is <= 0 or > MaximumOnnxBytes)
                throw Invalid($"ONNX byte count must be in 1..{MaximumOnnxBytes}.");
            string onnxSha256 = RequiredString(onnx, "sha256");
            if (onnxSha256.Length != 64 || ContainsNonHex(onnxSha256.AsSpan()))
                throw Invalid("ONNX SHA-256 must contain exactly 64 hexadecimal digits.");
            (string Name, int[] Shape) input = ReadTensor(onnx, "inputs", 4, cancellationToken);
            (string Name, int[] Shape) output = ReadTensor(onnx, "outputs", 3, cancellationToken);
            if (!input.Shape.AsSpan().SequenceEqual([1, 3, 640, 640]))
                throw new NotSupportedException(
                    $"YOLO ONNX metadata input shape must be [1,3,640,640], got {FormatShape(input.Shape)}.");
            int opset = ReadOpset(onnx, cancellationToken);

            JsonElement export = RequiredObject(root, "export");
            string format = RequiredString(export, "format");
            if (!format.Equals("onnx", StringComparison.Ordinal))
                throw new NotSupportedException($"YOLO export format '{format}' is not supported; expected 'onnx'.");
            int declaredOpset = RequiredInt32(export, "opset");
            if (declaredOpset != opset)
                throw Invalid("Export opset does not match ONNX graph metadata.");
            ValidateRequiredBoolean(export, "nms", false, "NMS-enabled exports are not supported.");
            ValidateRequiredBoolean(export, "half", false, "FP16 exports are not supported.");
            ValidateRequiredBoolean(export, "dynamic", false, "Dynamic-shape exports are not supported.");
            ValidateRequiredBoolean(export, "end2end", false, "End-to-end YOLO exports are not supported.");
            string precision = RequiredString(export, "precision");
            if (!precision.Equals("fp32", StringComparison.Ordinal))
                throw new NotSupportedException(
                    $"YOLO export precision '{precision}' is not supported; expected 'fp32'.");
            ValidateImageSize(export, cancellationToken);

            cancellationToken.ThrowIfCancellationRequested();
            return new(onnxName, onnxBytes, onnxSha256, opset, names,
                input.Name, input.Shape, output.Name, output.Shape);
        }
        catch (JsonException error)
        {
            throw Invalid("meta.json is not valid JSON.", error);
        }
    }

    private static string[] ReadNames(JsonElement value, CancellationToken cancellationToken)
    {
        if (value.ValueKind != JsonValueKind.Array)
            throw Invalid("Metadata 'names' must be an array.");
        if (value.GetArrayLength() is 0 or > MaximumClassNames)
            throw Invalid($"Metadata 'names' must contain 1..{MaximumClassNames} entries.");

        var names = new List<string>(value.GetArrayLength());
        var unique = new HashSet<string>(StringComparer.Ordinal);
        foreach (JsonElement element in value.EnumerateArray())
        {
            cancellationToken.ThrowIfCancellationRequested();
            string name = String(element, "names[]");
            if (string.IsNullOrWhiteSpace(name))
                throw Invalid("Class names must be nonblank strings.");
            if (name.IndexOf('\r') >= 0 || name.IndexOf('\n') >= 0)
                throw Invalid("Class names cannot contain line breaks.");
            if (!unique.Add(name))
                throw Invalid($"Class name '{name}' occurs more than once.");
            names.Add(name);
        }
        return names.ToArray();
    }

    private static void ValidateImageSize(JsonElement export, CancellationToken cancellationToken)
    {
        JsonElement imageSize = Required(export, "imgsz");
        if (imageSize.ValueKind != JsonValueKind.Array || imageSize.GetArrayLength() != 2)
            throw Invalid("Export 'imgsz' must be a two-element array.");

        var dimensions = new int[2];
        int index = 0;
        foreach (JsonElement element in imageSize.EnumerateArray())
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (element.ValueKind != JsonValueKind.Number || !element.TryGetInt32(out int dimension))
                throw Invalid("Export 'imgsz' entries must be integers.");
            dimensions[index++] = dimension;
        }
        if (dimensions[0] != 640 || dimensions[1] != 640)
            throw new NotSupportedException(
                $"YOLO export image size [{dimensions[0]},{dimensions[1]}] is not supported; expected [640,640].");
    }

    private static (string Name, int[] Shape) ReadTensor(JsonElement onnx, string property, int rank,
        CancellationToken cancellationToken)
    {
        JsonElement tensors = Required(onnx, property);
        if (tensors.ValueKind != JsonValueKind.Array || tensors.GetArrayLength() != 1)
            throw Invalid($"ONNX '{property}' must contain exactly one tensor.");

        JsonElement tensor = tensors[0];
        ValidateObject(tensor, $"'{property}[0]'");
        string name = RequiredString(tensor, "name");
        if (string.IsNullOrWhiteSpace(name))
            throw Invalid($"ONNX {property} tensor name must be nonblank.");
        if (RequiredInt32(tensor, "elem_type") != 1 ||
            !RequiredString(tensor, "data_type").Equals("FLOAT", StringComparison.Ordinal))
            throw new NotSupportedException($"ONNX {property} tensor must use FP32 values.");

        JsonElement shape = Required(tensor, "shape");
        if (shape.ValueKind != JsonValueKind.Array || shape.GetArrayLength() != rank)
            throw Invalid($"ONNX {property} tensor shape must contain exactly {rank} dimensions.");
        var dimensions = new int[rank];
        int index = 0;
        foreach (JsonElement element in shape.EnumerateArray())
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (element.ValueKind != JsonValueKind.Number || !element.TryGetInt32(out int dimension) ||
                dimension <= 0)
                throw Invalid($"ONNX {property} tensor shape must contain only positive static integers.");
            dimensions[index++] = dimension;
        }
        return (name, dimensions);
    }

    private static int ReadOpset(JsonElement onnx, CancellationToken cancellationToken)
    {
        JsonElement opsets = Required(onnx, "opsets");
        if (opsets.ValueKind != JsonValueKind.Array || opsets.GetArrayLength() != 1)
            throw Invalid("ONNX 'opsets' must contain exactly one default-domain entry.");

        cancellationToken.ThrowIfCancellationRequested();
        JsonElement entry = opsets[0];
        ValidateObject(entry, "'opsets[0]'");
        if (!RequiredString(entry, "domain").Equals(string.Empty, StringComparison.Ordinal))
            throw new NotSupportedException("ONNX opset metadata must use the default domain.");
        int version = RequiredInt32(entry, "version");
        if (version is < 11 or > 17)
            throw new NotSupportedException("YOLO ONNX opset must be in 11..17.");
        return version;
    }

    private static void ValidateRequiredBoolean(JsonElement parent, string name, bool expected, string message)
    {
        JsonElement value = Required(parent, name);
        if (value.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
            throw Invalid($"Export '{name}' must be a boolean.");
        if (value.GetBoolean() != expected)
            throw new NotSupportedException(message);
    }

    private static JsonElement RequiredObject(JsonElement parent, string name)
    {
        JsonElement value = Required(parent, name);
        ValidateObject(value, $"'{name}'");
        return value;
    }

    private static JsonElement Required(JsonElement parent, string name)
    {
        bool found = false;
        JsonElement value = default;
        foreach (JsonProperty property in parent.EnumerateObject())
        {
            if (!property.NameEquals(name)) continue;
            if (found) throw Invalid($"Metadata property '{name}' occurs more than once.");
            found = true;
            value = property.Value;
        }
        return found ? value : throw Invalid($"Metadata property '{name}' is required.");
    }

    private static string RequiredString(JsonElement parent, string name) => String(Required(parent, name), name);

    private static long RequiredInt64(JsonElement parent, string name)
    {
        JsonElement value = Required(parent, name);
        return value.ValueKind == JsonValueKind.Number && value.TryGetInt64(out long result)
            ? result
            : throw Invalid($"Metadata property '{name}' must be an integer.");
    }

    private static int RequiredInt32(JsonElement parent, string name)
    {
        JsonElement value = Required(parent, name);
        return value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out int result)
            ? result
            : throw Invalid($"Metadata property '{name}' must be an integer.");
    }

    private static string String(JsonElement value, string name)
    {
        if (value.ValueKind != JsonValueKind.String)
            throw Invalid($"Metadata property '{name}' must be a string.");
        return value.GetString()!;
    }

    private static void ValidateObject(JsonElement value, string name)
    {
        if (value.ValueKind != JsonValueKind.Object)
            throw Invalid($"Metadata object {name} is required.");
    }

    private static void ValidateUniqueProperties(JsonElement value, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (value.ValueKind == JsonValueKind.Object)
        {
            var properties = new HashSet<string>(StringComparer.Ordinal);
            foreach (JsonProperty property in value.EnumerateObject())
            {
                if (!properties.Add(property.Name))
                    throw Invalid($"Metadata property '{property.Name}' occurs more than once.");
                ValidateUniqueProperties(property.Value, cancellationToken);
            }
        }
        else if (value.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement element in value.EnumerateArray())
                ValidateUniqueProperties(element, cancellationToken);
        }
    }

    private static bool ContainsNonHex(ReadOnlySpan<char> value)
    {
        foreach (char character in value)
            if (!Uri.IsHexDigit(character)) return true;
        return false;
    }

    private static string FormatShape(ReadOnlySpan<int> shape) =>
        $"[{string.Join(',', shape.ToArray())}]";

    private static InvalidDataException Invalid(string message, Exception? innerException = null) =>
        innerException is null ? new InvalidDataException(message) : new InvalidDataException(message, innerException);
}
