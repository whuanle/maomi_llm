using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using Maomi.LLM.Runtime.Onnx;

internal static class YoloRealModelAcceptance
{
    private const int MaximumManifestBytes = 64 * 1024;
    private const int MaximumMetadataBytes = 1024 * 1024;
    private const int MaximumCases = 16;
    private const int MaximumImageBytes = 4 * 1024 * 1024;

    internal static void Run(string[] args)
    {
        string modelDirectory = RequiredValue(args, "--model");
        string imagePath = RequiredValue(args, "--image");
        int repeats = ParseInt(args, "--repeat", 3, 1, 100);
        float confidence = ParseFloat(args, "--confidence", 0.25f, 0, 1);
        float iou = ParseFloat(args, "--iou", 0.45f, 0, 1);
        int maxDetections = ParseInt(args, "--max-detections", 300, 1, YoloOptions.MaximumDetections);
        string? manifestPath = Value(args, "--manifest");
        string? tensorDumpDirectory = Value(args, "--tensor-dump");
        YoloBackend backend = YoloBackendParser.Parse(Value(args, "--backend"));

        ValidateArguments(args);
        if (backend == YoloBackend.OnnxRuntime && tensorDumpDirectory is not null)
            throw new ArgumentException("Argument --tensor-dump is supported only by the managed backend.");

        AcceptanceManifest? manifest = manifestPath is null ? null : LoadManifest(manifestPath);
        if (manifest is not null)
        {
            VerifyOptions(manifest, confidence, iou, maxDetections);
            VerifyModelMetadata(modelDirectory, manifest);
        }

        var options = new YoloOptions
        {
            ConfidenceThreshold = confidence,
            IouThreshold = iou,
            MaxDetections = maxDetections,
        };
        options.Validate();

        using YoloModel model = LoadModel(modelDirectory, backend);
        if (manifest is not null)
            VerifyModelGraph(model, manifest);
        using var session = model.CreateSession();
        AcceptanceCase? acceptanceCase = null;
        YoloDecodedImage decoded;
        if (manifest is null)
        {
            decoded = YoloImageDecoder.Load(imagePath, CancellationToken.None);
        }
        else
        {
            byte[] encoded = ReadBoundedFile(imagePath, MaximumImageBytes, "image");
            string imageHash = Convert.ToHexStringLower(SHA256.HashData(encoded));
            decoded = YoloImageDecoder.Load(encoded, CancellationToken.None);
            acceptanceCase = SelectCase(manifest, imageHash, decoded.Width, decoded.Height);
        }
        YoloImage image = decoded.AsImage();

        YoloBox[] expected = session.Detect(in image, options);
        for (int repeat = 1; repeat < repeats; repeat++)
        {
            YoloBox[] actual = session.Detect(in image, options);
            if (!actual.AsSpan().SequenceEqual(expected))
                throw new InvalidOperationException($"YOLO detection changed on repeat {repeat + 1}.");
        }
        if (manifest is not null && acceptanceCase is not null)
            VerifyBoxes(manifest, acceptanceCase, expected);

        Console.WriteLine(FormattableString.Invariant(
            $"backend={YoloBackendParser.GetName(backend)} image={decoded.Width}x{decoded.Height} repeats={repeats} boxes={expected.Length} confidence={confidence:F2} iou={iou:F2} maxDetections={maxDetections}"));
        if (manifest is not null && acceptanceCase is not null)
        {
            Console.WriteLine(FormattableString.Invariant(
                $"manifest={manifest.Schema} pythonParityInputMaxAbs={acceptanceCase.TensorParity.InputMaxAbs:R} pythonParityOutputMaxAbs={acceptanceCase.TensorParity.OutputMaxAbs:R}"));
        }
        for (int index = 0; index < expected.Length; index++)
        {
            YoloBox box = expected[index];
            Console.WriteLine(FormattableString.Invariant(
                $"box={index} x={box.X:R} y={box.Y:R} width={box.Width:R} height={box.Height:R} classId={box.ClassId} className={box.ClassName} confidence={box.Confidence:R}"));
        }
        if (tensorDumpDirectory is not null)
        {
            if (string.IsNullOrWhiteSpace(tensorDumpDirectory))
                throw new ArgumentException("Argument --tensor-dump cannot be blank.");
            DumpTensors(modelDirectory, decoded, tensorDumpDirectory);
        }
        Console.WriteLine("PASS YOLO real-model acceptance.");
    }

    internal static void RunManifestTests()
    {
        string fixturePath = Path.Combine(AppContext.BaseDirectory, "fixtures",
            "yolo-real-model-acceptance.json");
        AcceptanceManifest manifest = LoadManifest(fixturePath);
        AcceptanceCase expected = manifest.Cases[0];

        ExpectManifestMismatch(() =>
            SelectCase(manifest, new string('0', 64), expected.Width, expected.Height), "hash");

        YoloBox original = expected.Boxes[0];
        var changed = (YoloBox[])expected.Boxes.Clone();
        changed[0] = new YoloBox(original.X + manifest.Tolerances.Coordinate + 1,
            original.Y, original.Width, original.Height, original.ClassId, original.ClassName,
            original.Confidence);
        ExpectManifestMismatch(() => VerifyBoxes(manifest, expected, changed), "box");

        ExpectManifestMismatch(() => ParseManifest(new string(' ', MaximumManifestBytes + 1)), "limit");
        ExpectManifestMismatch(() => ParseManifest("{"), "JSON");
        Console.WriteLine("PASS YOLO real-model acceptance manifest mismatch checks.");
    }

    private static string RequiredValue(string[] args, string name)
    {
        string value = Value(args, name) ?? throw new ArgumentException($"Missing required argument {name}.");
        if (string.IsNullOrWhiteSpace(value))
            throw new ArgumentException($"Argument {name} cannot be blank.");
        return value;
    }

    private static int ParseInt(string[] args, string name, int defaultValue, int minimum, int maximum)
    {
        string? value = Value(args, name);
        if (value is null)
            return defaultValue;
        if (!int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out int result) ||
            result < minimum || result > maximum)
            throw new ArgumentException($"Argument {name} must be an integer in {minimum}..{maximum}.");
        return result;
    }

    private static float ParseFloat(string[] args, string name, float defaultValue, float minimum,
        float maximum)
    {
        string? value = Value(args, name);
        if (value is null)
            return defaultValue;
        if (!float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float result) ||
            !float.IsFinite(result) || result < minimum || result > maximum)
            throw new ArgumentException($"Argument {name} must be finite and in {minimum}..{maximum}.");
        return result;
    }

    private static string? Value(string[] args, string name)
    {
        string? value = null;
        for (int index = 0; index < args.Length; index++)
        {
            if (!args[index].Equals(name, StringComparison.Ordinal))
                continue;
            if (index + 1 >= args.Length || value is not null)
                throw new ArgumentException($"Argument {name} must appear exactly once with a value.");
            value = args[++index];
        }
        return value;
    }

    private static void ValidateArguments(string[] args)
    {
        var allowed = new HashSet<string>(StringComparer.Ordinal)
        {
            "--model", "--image", "--repeat", "--confidence", "--iou", "--max-detections",
            "--tensor-dump", "--manifest", "--backend",
        };
        for (int index = 0; index < args.Length; index += 2)
        {
            if (index + 1 >= args.Length || !allowed.Contains(args[index]))
                throw new ArgumentException($"Unknown or incomplete argument '{args[index]}'.");
        }
    }

    private static YoloModel LoadModel(string modelDirectory, YoloBackend backend) =>
        backend switch
        {
            YoloBackend.Managed => YoloRuntime.Load(modelDirectory),
            YoloBackend.OnnxRuntime => YoloOnnxRuntime.Load(modelDirectory),
            _ => throw new ArgumentOutOfRangeException(nameof(backend)),
        };

    internal static AcceptanceManifest LoadManifest(string path) => LoadManifestDocument(path).Manifest;

    internal static AcceptanceManifestDocument LoadManifestDocument(string path)
    {
        if (string.IsNullOrWhiteSpace(path))
            throw new ArgumentException("Argument --manifest cannot be blank.");
        byte[] bytes = ReadBoundedFile(path, MaximumManifestBytes, "manifest");
        return new(ParseManifest(bytes), Convert.ToHexStringLower(SHA256.HashData(bytes)));
    }

    private static AcceptanceManifest ParseManifest(byte[] bytes) =>
        ParseManifest(new UTF8Encoding(false, true).GetString(bytes));

    private static AcceptanceManifest ParseManifest(string json)
    {
        try
        {
            if (json.Length > MaximumManifestBytes)
                throw Invalid("Acceptance manifest exceeds the 64 KiB limit.");
            JsonObject root = (JsonNode.Parse(json) as JsonObject) ??
                throw Invalid("Acceptance manifest root must be an object.");

            string schema = RequiredString(root, "schema");
            if (!schema.Equals("maomi-yolo-real-model-acceptance-v1", StringComparison.Ordinal))
                throw Invalid("Acceptance manifest schema is not supported.");

            string sourceHash = RequiredHash(root, "sourceSha256");
            string onnxHash = RequiredHash(root, "onnxSha256");
            int[] inputShape = RequiredShape(root, "inputShape", 4);
            int[] outputShape = RequiredShape(root, "outputShape", 3);

            JsonObject options = RequiredObject(root, "options");
            var expectedOptions = new AcceptanceOptions(
                RequiredFloat(options, "confidenceThreshold"), RequiredFloat(options, "iouThreshold"),
                RequiredInt(options, "maxDetections"));
            ValidateOptions(expectedOptions);

            JsonObject tolerances = RequiredObject(root, "tolerances");
            var expectedTolerances = new AcceptanceTolerances(
                RequiredFloat(tolerances, "coordinate"), RequiredFloat(tolerances, "confidence"),
                RequiredDouble(tolerances, "inputMaxAbs"), RequiredDouble(tolerances, "outputMaxAbs"));
            ValidateTolerances(expectedTolerances);

            JsonArray cases = RequiredArray(root, "cases");
            if (cases.Count is 0 or > MaximumCases)
                throw Invalid($"Acceptance manifest cases must contain 1..{MaximumCases} entries.");
            var parsedCases = new AcceptanceCase[cases.Count];
            var imageHashes = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            for (int index = 0; index < cases.Count; index++)
            {
                JsonObject item = cases[index] as JsonObject ??
                    throw Invalid($"Acceptance manifest case {index} must be an object.");
                string imageHash = RequiredHash(item, "imageSha256");
                if (!imageHashes.Add(imageHash))
                    throw Invalid($"Acceptance manifest image SHA-256 {imageHash} occurs more than once.");

                JsonObject parity = RequiredObject(item, "tensorParity");
                var tensorParity = new AcceptanceParity(
                    RequiredDouble(parity, "inputMaxAbs"), RequiredInt(parity, "inputMismatchCount"),
                    RequiredDouble(parity, "outputMaxAbs"));
                if (!double.IsFinite(tensorParity.InputMaxAbs) || tensorParity.InputMaxAbs < 0 ||
                    tensorParity.InputMaxAbs > expectedTolerances.InputMaxAbs ||
                    tensorParity.InputMismatchCount != 0 ||
                    !double.IsFinite(tensorParity.OutputMaxAbs) || tensorParity.OutputMaxAbs < 0 ||
                    tensorParity.OutputMaxAbs > expectedTolerances.OutputMaxAbs)
                    throw Invalid($"Acceptance manifest case {index} tensor parity exceeds its tolerance.");

                JsonArray boxes = RequiredArray(item, "boxes");
                if (boxes.Count > YoloOptions.MaximumDetections)
                    throw Invalid($"Acceptance manifest case {index} has too many boxes.");
                var parsedBoxes = new YoloBox[boxes.Count];
                for (int boxIndex = 0; boxIndex < boxes.Count; boxIndex++)
                {
                    JsonObject box = boxes[boxIndex] as JsonObject ??
                        throw Invalid($"Acceptance manifest box {index}:{boxIndex} must be an object.");
                    var parsed = new YoloBox(
                        RequiredFloat(box, "x"), RequiredFloat(box, "y"),
                        RequiredFloat(box, "width"), RequiredFloat(box, "height"),
                        RequiredInt(box, "classId"), RequiredString(box, "className"),
                        RequiredFloat(box, "confidence"));
                    if (!IsFinite(parsed) || parsed.Width < 0 || parsed.Height < 0 ||
                        parsed.ClassId < 0 || parsed.ClassId >= YoloMeta.MaximumClassNames ||
                        string.IsNullOrWhiteSpace(parsed.ClassName) ||
                        parsed.Confidence is < 0 or > 1)
                        throw Invalid($"Acceptance manifest box {index}:{boxIndex} is invalid.");
                    parsedBoxes[boxIndex] = parsed;
                }

                int width = RequiredInt(item, "width");
                int height = RequiredInt(item, "height");
                if (width is <= 0 or > 4096 || height is <= 0 or > 4096)
                    throw Invalid($"Acceptance manifest case {index} dimensions are invalid.");
                parsedCases[index] = new AcceptanceCase(imageHash, width, height,
                    tensorParity, parsedBoxes);
            }

            return new AcceptanceManifest(schema, sourceHash, onnxHash, inputShape,
                outputShape, expectedOptions, expectedTolerances, parsedCases);
        }
        catch (InvalidDataException)
        {
            throw;
        }
        catch (Exception error) when (error is JsonException or DecoderFallbackException or InvalidOperationException)
        {
            throw Invalid("Acceptance manifest is not valid bounded JSON.", error);
        }
    }

    internal static void VerifyOptions(AcceptanceManifest manifest, float confidence,
        float iou, int maxDetections)
    {
        if (confidence != manifest.Options.ConfidenceThreshold ||
            iou != manifest.Options.IouThreshold || maxDetections != manifest.Options.MaxDetections)
            throw Invalid("Acceptance options do not match the frozen manifest.");
    }

    internal static void VerifyModelGraph(YoloModel model, AcceptanceManifest manifest)
    {
        VerifyShape(model.InputShape, manifest.InputShape, "compiled input");
        VerifyShape(model.OutputShape, manifest.OutputShape, "compiled output");
    }

    internal static void VerifyModelMetadata(string modelDirectory, AcceptanceManifest manifest)
    {
        byte[] metadataBytes = ReadBoundedFile(Path.Combine(modelDirectory, "meta.json"),
            MaximumMetadataBytes, "meta.json");
        JsonObject metadata = ParseMetadata(metadataBytes);
        JsonObject source = RequiredObject(metadata, "source");
        JsonObject onnx = RequiredObject(metadata, "onnx");

        if (!RequiredHash(source, "sha256").Equals(manifest.SourceSha256,
                StringComparison.OrdinalIgnoreCase))
            throw Invalid("Acceptance source SHA-256 does not match the frozen manifest.");
        if (!RequiredHash(onnx, "sha256").Equals(manifest.OnnxSha256,
                StringComparison.OrdinalIgnoreCase))
            throw Invalid("Acceptance ONNX SHA-256 does not match the frozen manifest.");

        JsonArray inputs = RequiredArray(onnx, "inputs");
        JsonArray outputs = RequiredArray(onnx, "outputs");
        if (inputs.Count != 1 || outputs.Count != 1)
            throw Invalid("Acceptance metadata must declare exactly one input and output.");
        JsonObject input = inputs[0] as JsonObject ?? throw Invalid("Metadata input must be an object.");
        JsonObject output = outputs[0] as JsonObject ?? throw Invalid("Metadata output must be an object.");
        VerifyShape(RequiredShape(input, "shape", 4), manifest.InputShape, "input");
        VerifyShape(RequiredShape(output, "shape", 3), manifest.OutputShape, "output");
    }

    internal static AcceptanceCase SelectCase(AcceptanceManifest manifest, string imageHash,
        int width, int height)
    {
        AcceptanceCase? selected = manifest.Cases.FirstOrDefault(testCase =>
            testCase.ImageSha256.Equals(imageHash, StringComparison.OrdinalIgnoreCase));
        if (selected is null)
            throw Invalid("Acceptance image hash has no frozen manifest case.");
        if (selected.Width != width || selected.Height != height)
            throw Invalid("Acceptance image dimensions do not match the frozen manifest case.");
        return selected;
    }

    internal static void VerifyBoxes(AcceptanceManifest manifest, AcceptanceCase expected,
        IReadOnlyList<YoloBox> actual)
    {
        if (expected.Boxes.Length != actual.Count)
            throw Invalid($"Acceptance box count mismatch: expected {expected.Boxes.Length}, got {actual.Count}.");
        for (int index = 0; index < actual.Count; index++)
        {
            YoloBox frozen = expected.Boxes[index];
            YoloBox detected = actual[index];
            bool coordinatesMatch =
                MathF.Abs(frozen.X - detected.X) <= manifest.Tolerances.Coordinate &&
                MathF.Abs(frozen.Y - detected.Y) <= manifest.Tolerances.Coordinate &&
                MathF.Abs(frozen.Width - detected.Width) <= manifest.Tolerances.Coordinate &&
                MathF.Abs(frozen.Height - detected.Height) <= manifest.Tolerances.Coordinate;
            if (!coordinatesMatch || frozen.ClassId != detected.ClassId ||
                !frozen.ClassName.Equals(detected.ClassName, StringComparison.Ordinal) ||
                MathF.Abs(frozen.Confidence - detected.Confidence) > manifest.Tolerances.Confidence)
                throw Invalid($"Acceptance box {index} does not match the frozen manifest.");
        }
    }

    private static void ValidateOptions(AcceptanceOptions options)
    {
        if (!float.IsFinite(options.ConfidenceThreshold) || options.ConfidenceThreshold is < 0 or > 1 ||
            !float.IsFinite(options.IouThreshold) || options.IouThreshold is < 0 or > 1 ||
            options.MaxDetections is < 1 or > YoloOptions.MaximumDetections)
            throw Invalid("Acceptance manifest detection options are invalid.");
    }

    private static void ValidateTolerances(AcceptanceTolerances tolerances)
    {
        if (!float.IsFinite(tolerances.Coordinate) || tolerances.Coordinate < 0 ||
            !float.IsFinite(tolerances.Confidence) || tolerances.Confidence is < 0 or > 1 ||
            !double.IsFinite(tolerances.InputMaxAbs) || tolerances.InputMaxAbs is < 0 or > 1 ||
            !double.IsFinite(tolerances.OutputMaxAbs) || tolerances.OutputMaxAbs is < 0 or > 1)
            throw Invalid("Acceptance manifest tolerances are invalid.");
    }

    private static void VerifyShape(int[] actual, int[] expected, string name)
    {
        if (!actual.AsSpan().SequenceEqual(expected))
            throw Invalid($"Acceptance {name} shape does not match the frozen manifest.");
    }

    private static bool IsFinite(YoloBox box) =>
        float.IsFinite(box.X) && float.IsFinite(box.Y) && float.IsFinite(box.Width) &&
        float.IsFinite(box.Height) && float.IsFinite(box.Confidence);

    private static JsonObject ParseMetadata(byte[] bytes)
    {
        try
        {
            string json = new UTF8Encoding(false, true).GetString(bytes);
            return (JsonNode.Parse(json) as JsonObject) ??
                throw Invalid("Metadata root must be an object.");
        }
        catch (InvalidDataException)
        {
            throw;
        }
        catch (Exception error) when (error is JsonException or DecoderFallbackException)
        {
            throw Invalid("meta.json is not valid UTF-8 JSON.", error);
        }
    }

    private static int[] RequiredShape(JsonObject parent, string name, int length)
    {
        JsonArray values = RequiredArray(parent, name);
        if (values.Count != length)
            throw Invalid($"Manifest '{name}' must contain {length} dimensions.");
        var result = new int[length];
        for (int index = 0; index < length; index++)
        {
            JsonNode? value = values[index];
            if (value is not JsonValue || !TryValue(value, out int dimension) || dimension <= 0)
                throw Invalid($"Manifest '{name}' dimensions must be positive integers.");
            result[index] = dimension;
        }
        return result;
    }

    private static string RequiredHash(JsonObject parent, string name)
    {
        string hash = RequiredString(parent, name);
        try
        {
            if (hash.Length != 64 || Convert.FromHexString(hash).Length != 32)
                throw new FormatException();
        }
        catch (FormatException)
        {
            throw Invalid($"Manifest '{name}' must be a SHA-256 hexadecimal digest.");
        }
        return hash;
    }

    private static JsonObject RequiredObject(JsonObject parent, string name) =>
        parent[name] as JsonObject ?? throw Invalid($"Manifest property '{name}' must be an object.");

    private static JsonArray RequiredArray(JsonObject parent, string name) =>
        parent[name] as JsonArray ?? throw Invalid($"Manifest property '{name}' must be an array.");

    private static string RequiredString(JsonObject parent, string name)
    {
        JsonNode? value = parent[name];
        if (value is not JsonValue || !TryValue(value, out string? result) || result is null)
            throw Invalid($"Manifest property '{name}' must be a string.");
        return result;
    }

    private static int RequiredInt(JsonObject parent, string name)
    {
        JsonNode? value = parent[name];
        if (value is not JsonValue || !TryValue(value, out int result))
            throw Invalid($"Manifest property '{name}' must be an integer.");
        return result;
    }

    private static float RequiredFloat(JsonObject parent, string name)
    {
        JsonNode? value = parent[name];
        if (value is not JsonValue || !TryValue(value, out float result))
            throw Invalid($"Manifest property '{name}' must be a number.");
        return result;
    }

    private static double RequiredDouble(JsonObject parent, string name)
    {
        JsonNode? value = parent[name];
        if (value is not JsonValue || !TryValue(value, out double result))
            throw Invalid($"Manifest property '{name}' must be a number.");
        return result;
    }

    private static bool TryValue<T>(JsonNode value, out T result)
    {
        try
        {
            result = value.GetValue<T>();
            return true;
        }
        catch (Exception error) when (error is InvalidOperationException or FormatException or OverflowException)
        {
            result = default!;
            return false;
        }
    }

    private static byte[] ReadBoundedFile(string path, int maximumBytes, string description)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
            64 * 1024, FileOptions.SequentialScan);
        long originalLength = stream.Length;
        if (originalLength > maximumBytes)
            throw Invalid($"Acceptance {description} exceeds the {maximumBytes}-byte limit.");
        var bytes = new byte[checked((int)originalLength)];
        int offset = 0;
        while (offset < bytes.Length)
        {
            int read = stream.Read(bytes.AsSpan(offset, bytes.Length - offset));
            if (read == 0)
                throw Invalid($"Acceptance {description} changed while it was being read.");
            offset += read;
        }
        if (stream.ReadByte() != -1 || stream.Length != originalLength)
            throw Invalid($"Acceptance {description} changed while it was being read.");
        return bytes;
    }

    private static void ExpectManifestMismatch(Action action, string marker)
    {
        try
        {
            action();
        }
        catch (InvalidDataException error)
        {
            if (!error.Message.Contains(marker, StringComparison.OrdinalIgnoreCase))
                throw new InvalidOperationException($"Manifest rejection did not identify {marker} mismatch.", error);
            return;
        }
        throw new InvalidOperationException($"Manifest {marker} mismatch was accepted.");
    }

    private static InvalidDataException Invalid(string message, Exception? innerException = null) =>
        innerException is null ? new InvalidDataException(message) : new InvalidDataException(message, innerException);

    private static void DumpTensors(string modelDirectory, YoloDecodedImage decoded,
        string destinationDirectory)
    {
        string[] onnxPaths = Directory.GetFiles(modelDirectory, "*.onnx");
        if (onnxPaths.Length != 1)
            throw new InvalidOperationException("The model directory must contain exactly one ONNX file for tensor comparison.");

        float[] input = new float[3 * 640 * 640];
        var preprocessor = new YoloPreprocessor();
        YoloImage image = decoded.AsImage();
        preprocessor.Prepare(in image, 640, input, CancellationToken.None);

        var loader = new ModelLoader(new EngineOptions
        {
            MaxControlledBytes = 512L << 20,
            MaxSessions = 1,
            MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount),
        });
        try
        {
            using var graph = loader.LoadOnnx(onnxPaths[0], [1, 3, 640, 640]);
            using var session = graph.CreateSession();
            float[] output = new float[graph.Output.Elements];
            session.Run(input, output);

            Directory.CreateDirectory(destinationDirectory);
            WriteFloats(Path.Combine(destinationDirectory, "input.f32le.bin"), input);
            WriteFloats(Path.Combine(destinationDirectory, "output.f32le.bin"), output);
            File.WriteAllLines(Path.Combine(destinationDirectory, "shape.txt"),
            [
                $"input={string.Join(',', graph.Input.Shape)}",
                $"output={string.Join(',', graph.Output.Shape)}",
            ]);
        }
        finally
        {
            loader.CpuScheduler.Dispose();
        }
    }

    private static void WriteFloats(string path, float[] values)
    {
        using var stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None);
        using var writer = new BinaryWriter(stream);
        for (int index = 0; index < values.Length; index++)
            writer.Write(values[index]);
    }

    internal sealed record AcceptanceManifestDocument(
        AcceptanceManifest Manifest,
        string Sha256);

    internal sealed record AcceptanceManifest(
        string Schema,
        string SourceSha256,
        string OnnxSha256,
        int[] InputShape,
        int[] OutputShape,
        AcceptanceOptions Options,
        AcceptanceTolerances Tolerances,
        AcceptanceCase[] Cases);

    internal sealed record AcceptanceOptions(
        float ConfidenceThreshold,
        float IouThreshold,
        int MaxDetections);

    internal sealed record AcceptanceTolerances(
        float Coordinate,
        float Confidence,
        double InputMaxAbs,
        double OutputMaxAbs);

    internal sealed record AcceptanceCase(
        string ImageSha256,
        int Width,
        int Height,
        AcceptanceParity TensorParity,
        YoloBox[] Boxes);

    internal sealed record AcceptanceParity(
        double InputMaxAbs,
        int InputMismatchCount,
        double OutputMaxAbs);
}
