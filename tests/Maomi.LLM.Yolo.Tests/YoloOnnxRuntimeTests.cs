using System.Security.Cryptography;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class YoloOnnxRuntimeTests
{
    internal static void Run()
    {
        using var temporary = new OnnxTemporaryDirectory();
        OnnxFixture fixture = CreateFixture(temporary.Path, "valid");
        RunOptionTests(fixture);
        RunParityTests(fixture);
        RunSessionTests(fixture);
        RunIntegrityTests(temporary.Path, fixture);
        RunGraphMetadataTests(temporary.Path);
        Console.WriteLine("PASS YOLO ONNX Runtime backend.");
    }

    private static void RunOptionTests(OnnxFixture fixture)
    {
        var defaults = new YoloOnnxRuntimeOptions();
        Check(defaults.ExpectedModelSha256 is null, "Expected native hash is optional.");
        Check(defaults.IntraOpNumThreads == Math.Min(4, Environment.ProcessorCount),
            "Native intra-op thread default.");
        Check(defaults.InterOpNumThreads == 1 && defaults.MaxSessions == 4,
            "Native inter-op and session defaults.");

        foreach (int value in new[] { -1, 0 })
        {
            ExpectArgument<ArgumentOutOfRangeException>(() => YoloOnnxRuntime.Load(
                fixture.DirectoryPath, new() { IntraOpNumThreads = value }),
                nameof(YoloOnnxRuntimeOptions.IntraOpNumThreads), "Invalid native intra-op threads.");
            ExpectArgument<ArgumentOutOfRangeException>(() => YoloOnnxRuntime.Load(
                fixture.DirectoryPath, new() { InterOpNumThreads = value }),
                nameof(YoloOnnxRuntimeOptions.InterOpNumThreads), "Invalid native inter-op threads.");
            ExpectArgument<ArgumentOutOfRangeException>(() => YoloOnnxRuntime.Load(
                fixture.DirectoryPath, new() { MaxSessions = value }),
                nameof(YoloOnnxRuntimeOptions.MaxSessions), "Invalid native session cap.");
        }

        foreach (string digest in new[] { "", new string('0', 63), new string('g', 64) })
        {
            ExpectArgument<ArgumentException>(() => YoloOnnxRuntime.Load(
                fixture.DirectoryPath, new() { ExpectedModelSha256 = digest }),
                nameof(YoloOnnxRuntimeOptions.ExpectedModelSha256), "Malformed expected native hash.");
        }
    }

    private static void RunParityTests(OnnxFixture fixture)
    {
        var image = CreateImage();
        YoloBox[] managed;
        using (YoloModel model = YoloRuntime.Load(fixture.DirectoryPath))
        using (YoloSession session = model.CreateSession())
            managed = session.Detect(in image);

        using (YoloModel model = YoloOnnxRuntime.Load(fixture.DirectoryPath))
        using (YoloSession session = model.CreateSession())
        {
            YoloBox[] native = session.Detect(in image);
            Check(native.SequenceEqual(managed), "ONNX Runtime boxes exactly match the managed backend.");
            for (int repeat = 0; repeat < 5; repeat++)
                Check(session.Detect(in image).SequenceEqual(managed),
                    "ONNX Runtime boxes remain stable across repeated detection.");

            using var cancelled = new CancellationTokenSource();
            cancelled.Cancel();
            OperationCanceledException cancellation = Expect<OperationCanceledException>(
                () =>
                {
                    var cancelledImage = CreateImage();
                    session.Detect(in cancelledImage, cancellationToken: cancelled.Token);
                },
                "ONNX Runtime observes pre-run cancellation.");
            Check(cancellation.CancellationToken == cancelled.Token,
                "ONNX Runtime cancellation retains the caller token.");
            Check(session.Detect(in image).SequenceEqual(managed),
                "ONNX Runtime session remains reusable after cancellation.");
        }
    }

    private static void RunSessionTests(OnnxFixture fixture)
    {
        YoloModel model = YoloOnnxRuntime.Load(fixture.DirectoryPath, new() { MaxSessions = 1 });
        long modelBytes = model.ReservedBytes;
        Check(modelBytes == fixture.ModelBytes && model.ActiveSessions == 0 &&
            model.ActiveBudgetSessions == 0, "Native model reserves serialized bytes only.");

        YoloSession first = model.CreateSession();
        long sessionBytes = model.ReservedBytes;
        Check(sessionBytes == modelBytes + ((3L * 640 * 640 + 6L * 2) * sizeof(float)),
            "Native session reserves fixed input and output buffers.");
        EngineException limit = Expect<EngineException>(() => model.CreateSession(),
            "Native model rejects a second session at the exact cap.");
        Check(limit.Code == EngineError.BudgetExceeded && limit.ObjectName == "sessions",
            "Native session cap returns BudgetExceeded.");
        Check(model.ActiveSessions == 1 && model.ActiveBudgetSessions == 1 &&
            model.ReservedBytes == sessionBytes, "Rejected native session leaves counters and bytes unchanged.");

        var firstImage = CreateImage();
        Check(first.Detect(in firstImage).Length == 2,
            "Existing native session remains usable after rejected admission.");
        first.Dispose();
        Check(model.ActiveSessions == 0 && model.ActiveBudgetSessions == 0 &&
            model.ReservedBytes == modelBytes, "Native session rollback restores the model baseline.");
        using (YoloSession replacement = model.CreateSession())
        {
            var replacementImage = CreateImage();
            Check(replacement.Detect(in replacementImage).Length == 2,
                "Native shared session remains reusable after admission rollback.");
        }

        YoloSession survivor = model.CreateSession();
        long retainedBytes = model.ReservedBytes;
        model.Dispose();
        model.Dispose();
        Check(model.ActiveSessions == 1 && model.ActiveBudgetSessions == 1 &&
            model.ReservedBytes == retainedBytes, "Native model close retains a live session.");
        Expect<ObjectDisposedException>(() => model.CreateSession(),
            "Closed native model refuses a new public session.");
        var survivorImage = CreateImage();
        Check(survivor.Detect(in survivorImage).Length == 2,
            "Native live session runs after model close.");
        survivor.Dispose();
        Check(model.ActiveSessions == 0 && model.ActiveBudgetSessions == 0 &&
            model.ReservedBytes == 0, "Final native session release disposes the shared session.");
    }

    private static void RunIntegrityTests(string root, OnnxFixture fixture)
    {
        using (YoloModel model = YoloOnnxRuntime.Load(fixture.DirectoryPath,
            new() { ExpectedModelSha256 = fixture.Sha256 }))
            Check(model is not null, "Matching expected native model hash is accepted.");
        Expect<InvalidDataException>(() => YoloOnnxRuntime.Load(fixture.DirectoryPath,
            new() { ExpectedModelSha256 = new string('0', 64) }),
            "Expected hash cannot bypass meta.json.");

        OnnxFixture tampered = CreateFixture(root, "tampered");
        byte[] bytes = File.ReadAllBytes(tampered.ModelPath);
        bytes[^1] ^= 1;
        File.WriteAllBytes(tampered.ModelPath, bytes);
        Expect<InvalidDataException>(() => YoloOnnxRuntime.Load(tampered.DirectoryPath,
            new() { ExpectedModelSha256 = tampered.Sha256 }), "Native load cannot bypass ONNX hash verification.");
    }

    private static void RunGraphMetadataTests(string root)
    {
        OnnxFixture name = CreateFixture(root, "name-mismatch", meta =>
            meta["onnx"]!["inputs"]![0]!["name"] = "images");
        Expect<InvalidDataException>(() => YoloOnnxRuntime.Load(name.DirectoryPath),
            "Native load rejects an actual graph input-name mismatch.");

        OnnxFixture opset = CreateFixture(root, "opset-mismatch", meta =>
        {
            meta["onnx"]!["opsets"]![0]!["version"] = 16;
            meta["export"]!["opset"] = 16;
        });
        Expect<InvalidDataException>(() => YoloOnnxRuntime.Load(opset.DirectoryPath),
            "Native load rejects an actual graph opset mismatch.");

        OnnxFixture shape = CreateFixture(root, "shape-mismatch", meta =>
            meta["onnx"]!["outputs"]![0]!["shape"] = new JsonArray(1, 6, 3));
        Expect<InvalidDataException>(() => YoloOnnxRuntime.Load(shape.DirectoryPath),
            "Native load rejects an actual graph output-shape mismatch.");
    }

    private static YoloImage CreateImage()
    {
        byte[] pixels = new byte[100 * 50 * 3];
        return new YoloImage(pixels, 100, 50, 100 * 3);
    }

    private static OnnxFixture CreateFixture(string root, string name, Action<JsonObject>? change = null)
    {
        string directory = Path.Combine(root, name);
        Directory.CreateDirectory(directory);
        byte[] onnxBytes = File.ReadAllBytes(Path.Combine(
            AppContext.BaseDirectory, "fixtures", "yolo_session_fixed.onnx"));
        string sha256 = Convert.ToHexStringLower(SHA256.HashData(onnxBytes));
        var metadata = new JsonObject
        {
            ["schema"] = "maomi-yolo-onnx-export-v1",
            ["task"] = "detect",
            ["names"] = new JsonArray("person", "car"),
            ["onnx"] = new JsonObject
            {
                ["name"] = "tiny.onnx",
                ["bytes"] = onnxBytes.Length,
                ["sha256"] = sha256,
                ["inputs"] = new JsonArray(new JsonObject
                {
                    ["name"] = "x",
                    ["shape"] = new JsonArray(1, 3, 640, 640),
                    ["elem_type"] = 1,
                    ["data_type"] = "FLOAT",
                }),
                ["outputs"] = new JsonArray(new JsonObject
                {
                    ["name"] = "y",
                    ["shape"] = new JsonArray(1, 6, 2),
                    ["elem_type"] = 1,
                    ["data_type"] = "FLOAT",
                }),
                ["opsets"] = new JsonArray(new JsonObject
                {
                    ["domain"] = "",
                    ["version"] = 17,
                }),
            },
            ["export"] = new JsonObject
            {
                ["format"] = "onnx",
                ["imgsz"] = new JsonArray(640, 640),
                ["opset"] = 17,
                ["dynamic"] = false,
                ["half"] = false,
                ["end2end"] = false,
                ["nms"] = false,
                ["precision"] = "fp32",
            },
        };
        change?.Invoke(metadata);
        string metaPath = Path.Combine(directory, "meta.json");
        string modelPath = Path.Combine(directory, "tiny.onnx");
        File.WriteAllText(metaPath, metadata.ToJsonString() + "\n");
        File.WriteAllText(Path.Combine(directory, "labels.txt"), "person\ncar\n");
        File.WriteAllBytes(modelPath, onnxBytes);
        return new(directory, modelPath, sha256, onnxBytes.Length);
    }

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException($"Test assertion failed: {message}");
    }

    private static T Expect<T>(Action action, string message) where T : Exception
    {
        try { action(); }
        catch (Exception error)
        {
            if (error.GetType() != typeof(T))
                throw new InvalidOperationException(
                    $"Expected exact {typeof(T).Name}, got {error.GetType().Name}: {message}", error);
            return (T)error;
        }
        throw new InvalidOperationException($"Expected {typeof(T).Name}: {message}");
    }

    private static T ExpectArgument<T>(Action action, string parameterName, string message)
        where T : ArgumentException
    {
        T error = Expect<T>(action, message);
        if (error.ParamName != parameterName)
            throw new InvalidOperationException(
                $"Expected parameter {parameterName}, got {error.ParamName ?? "<null>"}: {message}");
        return error;
    }

    private sealed record OnnxFixture(string DirectoryPath, string ModelPath, string Sha256, long ModelBytes);

    private sealed class OnnxTemporaryDirectory : IDisposable
    {
        internal OnnxTemporaryDirectory()
        {
            Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(),
                "maomi-yolo-onnxruntime-tests-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Path);
        }

        internal string Path { get; }

        public void Dispose()
        {
            try { Directory.Delete(Path, recursive: true); }
            catch { }
        }
    }
}
