using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Win32;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using Maomi.LLM.Runtime.Onnx;

internal static class YoloBenchmark
{
    private const int MaximumImages = 16;
    private const int MaximumWarmups = 50;
    private const int MaximumIterations = 1_000;
    private const int MaximumWorkers = 4;
    private const int MaximumImageBytes = 4 * 1024 * 1024;
    private const long ControlledBytes = 512L << 20;
    private const string OutputSchema = "maomi-yolo-benchmark-v1";

    internal static void Run(string[] args)
    {
        if (args is ["--help"])
        {
            PrintUsage();
            return;
        }

        BenchmarkOptions options = ParseOptions(args);
        YoloRealModelAcceptance.AcceptanceManifestDocument acceptanceDocument =
            YoloRealModelAcceptance.LoadManifestDocument(options.ManifestPath);
        YoloRealModelAcceptance.AcceptanceManifest acceptance = acceptanceDocument.Manifest;
        YoloRealModelAcceptance.VerifyOptions(
            acceptance,
            options.DetectionOptions.ConfidenceThreshold,
            options.DetectionOptions.IouThreshold,
            options.DetectionOptions.MaxDetections);
        YoloRealModelAcceptance.VerifyModelMetadata(options.ModelDirectory, acceptance);
        YoloValidatedPackage package = YoloRuntime.ReadValidatedPackage(
            options.ModelDirectory, acceptance.OnnxSha256, CancellationToken.None);
        ModelDescription modelDescription = DescribeModel(options.ModelDirectory, package);
        InputImage[] images = DescribeImages(options.ImagePaths, acceptance);
        using YoloModel model = LoadModel(modelDescription, package, options);
        YoloRealModelAcceptance.VerifyModelGraph(model, acceptance);
        List<ImageBenchmarkResult> imageResults;
        int[] inputShape;
        int[] outputShape;
        string? onnxRuntimePackageVersion = null;
        string? onnxRuntimeVersion = null;
        if (options.Backend == YoloBackend.Managed)
        {
            var loader = new ModelLoader(new EngineOptions
            {
                MaxControlledBytes = ControlledBytes,
                MaxSessions = 1,
                MaxCpuConcurrency = options.CpuConcurrency,
                ExpectedModelSha256 = modelDescription.Metadata.OnnxSha256,
                CpuKernels = new() { AllowFp32Accumulation = true },
            });
            try
            {
                using OnnxModel graph = loader.LoadOnnx(
                    modelDescription.OnnxPath, [1, 3, 640, 640]);
                imageResults = MeasureImages(model, graph, null, images,
                    modelDescription.Metadata.Names, acceptance, options);
                inputShape = graph.Input.Shape.ToArray();
                outputShape = graph.Output.Shape.ToArray();
            }
            finally
            {
                loader.CpuScheduler.Dispose();
            }
        }
        else if (options.Backend == YoloBackend.OnnxRuntime)
        {
            YoloOnnxRuntimeOptions runtimeOptions = CreateOnnxRuntimeOptions(
                modelDescription, options);
            using var inference = new OnnxRuntimeYoloInferenceModel(
                package, runtimeOptions, CancellationToken.None);
            imageResults = MeasureImages(model, null, inference, images,
                modelDescription.Metadata.Names, acceptance, options);
            inputShape = inference.InputShape.ToArray();
            outputShape = inference.OutputShape.ToArray();
            onnxRuntimePackageVersion = OnnxRuntimeYoloInferenceModel.PackageVersion;
            onnxRuntimeVersion = OnnxRuntimeYoloInferenceModel.RuntimeVersion;
        }
        else
        {
            throw new ArgumentOutOfRangeException(nameof(options.Backend));
        }

        var report = new BenchmarkReport(
            options, acceptanceDocument, modelDescription, EnvironmentDescription.Capture(),
            imageResults, inputShape, outputShape,
            onnxRuntimePackageVersion, onnxRuntimeVersion);
        JsonObject json = BuildJson(report);
        string jsonText = json.ToJsonString(new JsonSerializerOptions
        {
            WriteIndented = true,
        });
        string? outputPath = options.OutputPath is null
            ? null
            : Path.GetFullPath(options.OutputPath);
        if (outputPath is not null)
        {
            string? parent = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrEmpty(parent))
                Directory.CreateDirectory(parent);
            File.WriteAllText(outputPath, jsonText + Environment.NewLine,
                new UTF8Encoding(false));
        }
        PrintSummary(report, outputPath);
    }

    private static YoloModel LoadModel(ModelDescription model, YoloValidatedPackage package,
        BenchmarkOptions options)
    {
        if (options.Backend == YoloBackend.Managed)
        {
            var engineOptions = new EngineOptions
            {
                MaxControlledBytes = ControlledBytes,
                MaxSessions = Math.Max(4, options.WorkerCounts.Max()),
                MaxCpuConcurrency = options.CpuConcurrency,
                ExpectedModelSha256 = model.Metadata.OnnxSha256,
                CpuKernels = new() { AllowFp32Accumulation = true },
            };
            return YoloRuntime.LoadWithOptions(model.DirectoryPath, engineOptions);
        }
        if (options.Backend == YoloBackend.OnnxRuntime)
        {
            YoloOnnxRuntimeOptions runtimeOptions = CreateOnnxRuntimeOptions(model, options);
            runtimeOptions.Validate();
            return YoloRuntime.LoadWithFactory(
                package,
                verified => new OnnxRuntimeYoloInferenceModel(
                    verified, runtimeOptions, CancellationToken.None),
                CancellationToken.None);
        }
        throw new ArgumentOutOfRangeException(nameof(options.Backend));
    }

    private static YoloOnnxRuntimeOptions CreateOnnxRuntimeOptions(
        ModelDescription model, BenchmarkOptions options) => new()
    {
        ExpectedModelSha256 = model.Metadata.OnnxSha256,
        IntraOpNumThreads = options.CpuConcurrency,
        InterOpNumThreads = 1,
        MaxSessions = Math.Max(4, options.WorkerCounts.Max()),
    };

    private static List<ImageBenchmarkResult> MeasureImages(
        YoloModel model, OnnxModel? graph, OnnxRuntimeYoloInferenceModel? onnxRuntime,
        InputImage[] images, IReadOnlyList<string> names,
        YoloRealModelAcceptance.AcceptanceManifest acceptance, BenchmarkOptions options)
    {
        var imageResults = new List<ImageBenchmarkResult>(images.Length);
        foreach (InputImage input in images)
        {
            EndToEndMeasurement endToEnd = MeasureEndToEnd(
                model, input, acceptance, options, out YoloBox[] expectedBoxes);
            PipelineMeasurement pipeline;
            if (graph is not null)
                pipeline = MeasurePipeline(graph, input, expectedBoxes, names, options);
            else if (onnxRuntime is not null)
                pipeline = MeasureOnnxRuntimePipeline(
                    onnxRuntime, input, expectedBoxes, names, options);
            else
                throw new InvalidOperationException("A benchmark inference pipeline was not selected.");

            ConcurrencyMeasurement serial = MeasureSerial(
                model, input, expectedBoxes, options);
            var independentSessions = new List<ConcurrencyMeasurement>(
                options.WorkerCounts.Length);
            foreach (int workerCount in options.WorkerCounts)
            {
                independentSessions.Add(MeasureIndependentSessions(
                    model, input, expectedBoxes, options, workerCount));
            }

            int correctnessChecks = endToEnd.CorrectnessChecks +
                pipeline.CorrectnessChecks + serial.CorrectnessChecks +
                independentSessions.Sum(result => result.CorrectnessChecks);
            imageResults.Add(new ImageBenchmarkResult(
                input, pipeline, endToEnd, serial, independentSessions,
                expectedBoxes, correctnessChecks));
        }
        return imageResults;
    }

    internal static void RunStatisticsTests()
    {
        var statistics = Summarize(
            [10, 20, 30, 40],
            [1, 2, 3, 4]);
        CheckClose(statistics.MeanMilliseconds, 25, "Statistics mean.");
        CheckClose(statistics.P50Milliseconds, 20, "Statistics nearest-rank p50.");
        CheckClose(statistics.P95Milliseconds, 40, "Statistics nearest-rank p95.");
        CheckClose(statistics.MinimumMilliseconds, 10, "Statistics minimum.");
        CheckClose(statistics.MaximumMilliseconds, 40, "Statistics maximum.");
        Check(statistics.TotalAllocatedBytes == 10, "Statistics allocation total.");
        CheckClose(statistics.MeanAllocatedBytes, 2.5, "Statistics allocation mean.");
        Check(statistics.SamplesMilliseconds.SequenceEqual(new double[] { 10, 20, 30, 40 }),
            "Statistics preserve sample order.");

        var one = Summarize([7], [9]);
        CheckClose(one.P50Milliseconds, 7, "One-sample p50.");
        CheckClose(one.P95Milliseconds, 7, "One-sample p95.");
    }

    internal static void RunOptionParsingTests()
    {
        string[] required =
            ["--model", "model", "--image", "image", "--manifest", "manifest"];
        Check(ParseOptions(required).Backend == YoloBackend.Managed,
            "Benchmark backend defaults to managed.");
        Check(ParseOptions([.. required, "--backend", "managed"]).Backend == YoloBackend.Managed,
            "Benchmark accepts managed backend.");
        Check(ParseOptions([.. required, "--backend", "onnxruntime"]).Backend == YoloBackend.OnnxRuntime,
            "Benchmark accepts ONNX Runtime backend.");
        try
        {
            ParseOptions([.. required, "--backend", "onnx-runtime"]);
        }
        catch (ArgumentException)
        {
            return;
        }
        throw new InvalidOperationException("Invalid benchmark backend spelling was accepted.");
    }

    internal static void RunReportPathTests()
    {
        Check(ReportPathIdentifier(@"F:\workspace\private\yolov8n") == "yolov8n",
            "Windows model directories are serialized as basenames.");
        Check(ReportPathIdentifier("/home/private/artifacts/bus.png") == "bus.png",
            "Unix image paths are serialized as basenames.");
        Check(ReportPathIdentifier(@"C:\private\yolov8n\meta.json") == "meta.json",
            "Windows metadata paths are serialized as basenames.");
        Check(ReportPathIdentifier("relative/models/yolov8n.onnx") == "yolov8n.onnx",
            "Relative ONNX paths are serialized as basenames.");

        var malicious = new JsonObject
        {
            ["schema"] = "maomi-yolo-onnx-export-v1",
            ["task"] = "detect",
            ["source"] = new JsonObject
            {
                ["name"] = @"C:\private\checkpoint.pt",
                ["bytes"] = 1,
                ["sha256"] = new string('a', 64),
                ["localPath"] = @"C:\secret\checkpoint.pt",
            },
            ["unexpected"] = "private-unexpected-value",
            ["export"] = new JsonObject
            {
                ["format"] = "onnx",
                ["device"] = @"D:\private\cuda-device",
                ["localPath"] = @"D:\secret\export",
            },
            ["versions"] = new JsonObject
            {
                ["ultralytics"] = @"E:\private\ultralytics",
                ["torch"] = "https://user@example.invalid/torch",
                ["onnx"] = "1.17.0",
                ["secretVersionPath"] = @"E:\secret",
            },
        };
        string publicMetadata = BuildPublicMetadata(malicious).ToJsonString();
        Check(!publicMetadata.Contains("private-unexpected-value", StringComparison.Ordinal) &&
            !publicMetadata.Contains("secret", StringComparison.OrdinalIgnoreCase) &&
            !publicMetadata.Contains("unexpected", StringComparison.Ordinal) &&
            !publicMetadata.Contains("private", StringComparison.OrdinalIgnoreCase) &&
            !publicMetadata.Contains("user@example.invalid", StringComparison.OrdinalIgnoreCase),
            "Public metadata redacts unsafe strings and excludes unexpected fields.");
        Check(publicMetadata.Contains("checkpoint.pt", StringComparison.Ordinal),
            "Public metadata retains the safe source basename.");
        JsonObject export = BuildPublicMetadata(malicious)["export"]!.AsObject();
        JsonObject versions = BuildPublicMetadata(malicious)["versions"]!.AsObject();
        Check(export["device"]!.GetValue<string>() == "[redacted]" &&
            versions["ultralytics"]!.GetValue<string>() == "[redacted]" &&
            versions["torch"]!.GetValue<string>() == "[redacted]",
            "Unsafe device and version strings are explicitly redacted.");
        Check(IsSafeEvidenceString("cpu") &&
            IsSafeEvidenceString("8.3.85") &&
            IsSafeEvidenceString("2.6.0+cpu") &&
            IsSafeEvidenceString("1.17.0") &&
            IsSafeEvidenceString("traffic light"),
            "Normal evidence tokens and class labels remain public.");

        using var temporary = new TemporaryDirectory();
        string exactLimitImage = Path.Combine(temporary.Path, "exact-limit.png");
        using (var stream = new FileStream(exactLimitImage, FileMode.Create, FileAccess.Write))
            stream.SetLength(MaximumImageBytes);
        Check(ReadBoundedImage(exactLimitImage, MaximumImageBytes).Length == MaximumImageBytes,
            "Exact image allocation bound is accepted.");

        string oversizedImage = Path.Combine(temporary.Path, "oversized.png");
        using (var stream = new FileStream(oversizedImage, FileMode.Create, FileAccess.Write))
            stream.SetLength(MaximumImageBytes + 1L);
        ExpectReadFailure<ArgumentException>(
            () => ReadBoundedImage(oversizedImage, MaximumImageBytes),
            "Oversized image allocation bound was not enforced.");

        using (var postOpenOversized = new BoundedReadTestStream(
            [], MaximumImageBytes + 1L))
        {
            ExpectReadFailure<ArgumentException>(
                () => ReadBoundedImageStream(postOpenOversized, MaximumImageBytes, "test"),
                "Post-open oversized image bound was not enforced.");
        }

        using (var shortRead = new BoundedReadTestStream([1], 2))
        {
            ExpectReadFailure<InvalidDataException>(
                () => ReadBoundedImageStream(shortRead, MaximumImageBytes, "test"),
                "Short actual read was not rejected.");
        }

        using (var changedLength = new BoundedReadTestStream([1, 2], 2, 3))
        {
            ExpectReadFailure<InvalidDataException>(
                () => ReadBoundedImageStream(changedLength, MaximumImageBytes, "test"),
                "Changed post-open image length was not rejected.");
        }
    }

    private static EndToEndMeasurement MeasureEndToEnd(
        YoloModel model, InputImage input,
        YoloRealModelAcceptance.AcceptanceManifest acceptance,
        BenchmarkOptions options, out YoloBox[] expectedBoxes)
    {
        using YoloSession session = model.CreateSession();
        YoloBox[]? expected = null;
        for (int iteration = 0; iteration < options.WarmupIterations; iteration++)
        {
            YoloImage image = input.Decoded.AsImage();
            YoloBox[] boxes = session.Detect(in image, options.DetectionOptions);
            expected ??= boxes;
            YoloRealModelAcceptance.VerifyBoxes(acceptance, input.AcceptanceCase, boxes);
            AssertExact(expected, boxes, $"{input.Path} public Detect warmup {iteration + 1}");
        }

        double[] samples = new double[options.MeasuredIterations];
        long[] allocations = new long[options.MeasuredIterations];
        int correctnessChecks = Math.Max(0, options.WarmupIterations - 1);
        for (int iteration = 0; iteration < options.MeasuredIterations; iteration++)
        {
            YoloImage image = input.Decoded.AsImage();
            long allocationStart = GC.GetAllocatedBytesForCurrentThread();
            long timestampStart = Stopwatch.GetTimestamp();
            YoloBox[] boxes = session.Detect(in image, options.DetectionOptions);
            long timestampEnd = Stopwatch.GetTimestamp();
            long allocationEnd = GC.GetAllocatedBytesForCurrentThread();
            expected ??= boxes;
            YoloRealModelAcceptance.VerifyBoxes(acceptance, input.AcceptanceCase, boxes);
            AssertExact(expected, boxes, $"{input.Path} public Detect iteration {iteration + 1}");
            samples[iteration] = Milliseconds(timestampStart, timestampEnd);
            allocations[iteration] = allocationEnd - allocationStart;
            correctnessChecks++;
        }

        expectedBoxes = expected ?? throw new InvalidOperationException(
            "The measured public Detect loop produced no result.");
        return new EndToEndMeasurement(Summarize(samples, allocations), correctnessChecks);
    }

    private static PipelineMeasurement MeasurePipeline(
        OnnxModel graph, InputImage input, YoloBox[] expectedBoxes,
        IReadOnlyList<string> names, BenchmarkOptions options)
    {
        using OnnxSession session = graph.CreateSession();
        var preprocessor = new YoloPreprocessor();
        var postprocessor = new YoloPostProcessor();
        float[] modelInput = new float[graph.Input.Elements];
        float[] modelOutput = new float[graph.Output.Elements];
        int[] outputShape = graph.Output.Shape.ToArray();
        YoloImage image = input.Decoded.AsImage();

        for (int iteration = 0; iteration < options.WarmupIterations; iteration++)
        {
            YoloLetterbox letterbox = preprocessor.Prepare(
                in image, 640, modelInput, CancellationToken.None);
            session.Run(modelInput, modelOutput);
            YoloBox[] boxes = postprocessor.Process(
                modelOutput, outputShape, names, options.DetectionOptions);
            Restore(preprocessor, boxes, in letterbox);
            AssertExact(expectedBoxes, boxes,
                $"{input.Path} component pipeline warmup {iteration + 1}");
        }

        double[] preprocessing = new double[options.MeasuredIterations];
        double[] inference = new double[options.MeasuredIterations];
        double[] postprocessing = new double[options.MeasuredIterations];
        double[] restoration = new double[options.MeasuredIterations];
        long[] preprocessingAllocations = new long[options.MeasuredIterations];
        long[] inferenceAllocations = new long[options.MeasuredIterations];
        long[] postprocessingAllocations = new long[options.MeasuredIterations];
        long[] restorationAllocations = new long[options.MeasuredIterations];
        YoloLetterbox lastLetterbox = default;
        for (int iteration = 0; iteration < options.MeasuredIterations; iteration++)
        {
            long allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
            long timestampStart = Stopwatch.GetTimestamp();
            lastLetterbox = preprocessor.Prepare(
                in image, 640, modelInput, CancellationToken.None);
            long timestampEnd = Stopwatch.GetTimestamp();
            long allocatedAfter = GC.GetAllocatedBytesForCurrentThread();
            preprocessing[iteration] = Milliseconds(timestampStart, timestampEnd);
            preprocessingAllocations[iteration] = allocatedAfter - allocatedBefore;

            allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
            timestampStart = Stopwatch.GetTimestamp();
            session.Run(modelInput, modelOutput);
            timestampEnd = Stopwatch.GetTimestamp();
            allocatedAfter = GC.GetAllocatedBytesForCurrentThread();
            inference[iteration] = Milliseconds(timestampStart, timestampEnd);
            inferenceAllocations[iteration] = allocatedAfter - allocatedBefore;

            allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
            timestampStart = Stopwatch.GetTimestamp();
            YoloBox[] boxes = postprocessor.Process(
                modelOutput, outputShape, names, options.DetectionOptions);
            timestampEnd = Stopwatch.GetTimestamp();
            allocatedAfter = GC.GetAllocatedBytesForCurrentThread();
            postprocessing[iteration] = Milliseconds(timestampStart, timestampEnd);
            postprocessingAllocations[iteration] = allocatedAfter - allocatedBefore;

            allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
            timestampStart = Stopwatch.GetTimestamp();
            Restore(preprocessor, boxes, in lastLetterbox);
            timestampEnd = Stopwatch.GetTimestamp();
            allocatedAfter = GC.GetAllocatedBytesForCurrentThread();
            restoration[iteration] = Milliseconds(timestampStart, timestampEnd);
            restorationAllocations[iteration] = allocatedAfter - allocatedBefore;
            AssertExact(expectedBoxes, boxes,
                $"{input.Path} component pipeline iteration {iteration + 1}");
        }

        var workCounter = new PostprocessWorkCounter();
        var instrumentedPostprocessor = new YoloPostProcessor(workCounter);
        YoloBox[] instrumentedBoxes = instrumentedPostprocessor.Process(
            modelOutput, outputShape, names, options.DetectionOptions);
        Restore(preprocessor, instrumentedBoxes, in lastLetterbox);
        AssertExact(expectedBoxes, instrumentedBoxes,
            $"{input.Path} instrumented component pipeline");

        return new PipelineMeasurement(
            Summarize(preprocessing, preprocessingAllocations),
            Summarize(inference, inferenceAllocations),
            Summarize(postprocessing, postprocessingAllocations),
            Summarize(restoration, restorationAllocations),
            workCounter.DecodeCalls,
            workCounter.NmsCalls,
            YoloPostProcessor.MaximumNmsComparisons,
            instrumentedBoxes.Length,
            options.WarmupIterations + options.MeasuredIterations + 1);
    }

    private static PipelineMeasurement MeasureOnnxRuntimePipeline(
        OnnxRuntimeYoloInferenceModel inference, InputImage input, YoloBox[] expectedBoxes,
        IReadOnlyList<string> names, BenchmarkOptions options)
    {
        using IYoloInferenceSession session = inference.CreateSession();
        var preprocessor = new YoloPreprocessor();
        var postprocessor = new YoloPostProcessor();
        Memory<float> modelInput = session.Input;
        Memory<float> modelOutput = session.Output;
        int[] outputShape = inference.OutputShape;
        YoloImage image = input.Decoded.AsImage();

        for (int iteration = 0; iteration < options.WarmupIterations; iteration++)
        {
            YoloLetterbox letterbox = preprocessor.Prepare(
                in image, 640, modelInput.Span, CancellationToken.None);
            session.Run(CancellationToken.None);
            YoloBox[] boxes = postprocessor.Process(
                modelOutput.Span, outputShape, names, options.DetectionOptions);
            Restore(preprocessor, boxes, in letterbox);
            AssertExact(expectedBoxes, boxes,
                $"{input.Path} ORT component pipeline warmup {iteration + 1}");
        }

        double[] preprocessing = new double[options.MeasuredIterations];
        double[] rawInference = new double[options.MeasuredIterations];
        double[] postprocessing = new double[options.MeasuredIterations];
        double[] restoration = new double[options.MeasuredIterations];
        long[] preprocessingAllocations = new long[options.MeasuredIterations];
        long[] rawInferenceAllocations = new long[options.MeasuredIterations];
        long[] postprocessingAllocations = new long[options.MeasuredIterations];
        long[] restorationAllocations = new long[options.MeasuredIterations];
        YoloLetterbox lastLetterbox = default;
        for (int iteration = 0; iteration < options.MeasuredIterations; iteration++)
        {
            long allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
            long timestampStart = Stopwatch.GetTimestamp();
            lastLetterbox = preprocessor.Prepare(
                in image, 640, modelInput.Span, CancellationToken.None);
            long timestampEnd = Stopwatch.GetTimestamp();
            long allocatedAfter = GC.GetAllocatedBytesForCurrentThread();
            preprocessing[iteration] = Milliseconds(timestampStart, timestampEnd);
            preprocessingAllocations[iteration] = allocatedAfter - allocatedBefore;

            allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
            timestampStart = Stopwatch.GetTimestamp();
            session.Run(CancellationToken.None);
            timestampEnd = Stopwatch.GetTimestamp();
            allocatedAfter = GC.GetAllocatedBytesForCurrentThread();
            rawInference[iteration] = Milliseconds(timestampStart, timestampEnd);
            rawInferenceAllocations[iteration] = allocatedAfter - allocatedBefore;

            allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
            timestampStart = Stopwatch.GetTimestamp();
            YoloBox[] boxes = postprocessor.Process(
                modelOutput.Span, outputShape, names, options.DetectionOptions);
            timestampEnd = Stopwatch.GetTimestamp();
            allocatedAfter = GC.GetAllocatedBytesForCurrentThread();
            postprocessing[iteration] = Milliseconds(timestampStart, timestampEnd);
            postprocessingAllocations[iteration] = allocatedAfter - allocatedBefore;

            allocatedBefore = GC.GetAllocatedBytesForCurrentThread();
            timestampStart = Stopwatch.GetTimestamp();
            Restore(preprocessor, boxes, in lastLetterbox);
            timestampEnd = Stopwatch.GetTimestamp();
            allocatedAfter = GC.GetAllocatedBytesForCurrentThread();
            restoration[iteration] = Milliseconds(timestampStart, timestampEnd);
            restorationAllocations[iteration] = allocatedAfter - allocatedBefore;
            AssertExact(expectedBoxes, boxes,
                $"{input.Path} ORT component pipeline iteration {iteration + 1}");
        }

        var workCounter = new PostprocessWorkCounter();
        var instrumentedPostprocessor = new YoloPostProcessor(workCounter);
        YoloBox[] instrumentedBoxes = instrumentedPostprocessor.Process(
            modelOutput.Span, outputShape, names, options.DetectionOptions);
        Restore(preprocessor, instrumentedBoxes, in lastLetterbox);
        AssertExact(expectedBoxes, instrumentedBoxes,
            $"{input.Path} instrumented ORT component pipeline");

        return new PipelineMeasurement(
            Summarize(preprocessing, preprocessingAllocations),
            Summarize(rawInference, rawInferenceAllocations),
            Summarize(postprocessing, postprocessingAllocations),
            Summarize(restoration, restorationAllocations),
            workCounter.DecodeCalls,
            workCounter.NmsCalls,
            YoloPostProcessor.MaximumNmsComparisons,
            instrumentedBoxes.Length,
            options.WarmupIterations + options.MeasuredIterations + 1);
    }

    private static ConcurrencyMeasurement MeasureSerial(
        YoloModel model, InputImage input, YoloBox[] expectedBoxes, BenchmarkOptions options)
    {
        using YoloSession session = model.CreateSession();
        for (int iteration = 0; iteration < options.WarmupIterations; iteration++)
        {
            YoloImage image = input.Decoded.AsImage();
            YoloBox[] boxes = session.Detect(in image, options.DetectionOptions);
            AssertExact(expectedBoxes, boxes,
                $"{input.Path} serial warmup {iteration + 1}");
        }

        MemorySnapshot before = MemorySnapshot.Capture();
        double[] samples = new double[options.ConcurrencyIterations];
        long[] allocations = new long[options.ConcurrencyIterations];
        long wallStart = Stopwatch.GetTimestamp();
        for (int iteration = 0; iteration < options.ConcurrencyIterations; iteration++)
        {
            YoloImage image = input.Decoded.AsImage();
            long allocationStart = GC.GetAllocatedBytesForCurrentThread();
            long timestampStart = Stopwatch.GetTimestamp();
            YoloBox[] boxes = session.Detect(in image, options.DetectionOptions);
            long timestampEnd = Stopwatch.GetTimestamp();
            long allocationEnd = GC.GetAllocatedBytesForCurrentThread();
            AssertExact(expectedBoxes, boxes,
                $"{input.Path} serial iteration {iteration + 1}");
            samples[iteration] = Milliseconds(timestampStart, timestampEnd);
            allocations[iteration] = allocationEnd - allocationStart;
        }
        long wallEnd = Stopwatch.GetTimestamp();
        MemorySnapshot after = MemorySnapshot.Capture();
        StatisticsSummary aggregate = Summarize(samples, allocations);
        double elapsedMilliseconds = Milliseconds(wallStart, wallEnd);
        return new ConcurrencyMeasurement(
            "serial",
            1,
            options.ConcurrencyIterations,
            elapsedMilliseconds,
            Throughput(options.ConcurrencyIterations, elapsedMilliseconds),
            aggregate,
            [new WorkerMeasurement(0, aggregate)],
            before,
            after,
            options.WarmupIterations + options.ConcurrencyIterations);
    }

    private static ConcurrencyMeasurement MeasureIndependentSessions(
        YoloModel model, InputImage input, YoloBox[] expectedBoxes,
        BenchmarkOptions options, int workerCount)
    {
        var sessions = new YoloSession[workerCount];
        try
        {
            for (int worker = 0; worker < workerCount; worker++)
                sessions[worker] = model.CreateSession();

            var samples = new double[workerCount][];
            var allocations = new long[workerCount][];
            for (int worker = 0; worker < workerCount; worker++)
            {
                samples[worker] = new double[options.ConcurrencyIterations];
                allocations[worker] = new long[options.ConcurrencyIterations];
            }

            using var ready = new CountdownEvent(workerCount);
            using var start = new ManualResetEventSlim(false);
            var tasks = new Task[workerCount];
            for (int worker = 0; worker < workerCount; worker++)
            {
                int capturedWorker = worker;
                tasks[worker] = Task.Factory.StartNew(
                    () => RunWorker(
                        sessions[capturedWorker], input, expectedBoxes, options,
                        samples[capturedWorker], allocations[capturedWorker],
                        ready, start, capturedWorker),
                    CancellationToken.None,
                    TaskCreationOptions.LongRunning,
                    TaskScheduler.Default);
            }

            ready.Wait();
            MemorySnapshot before = MemorySnapshot.Capture();
            long wallStart = Stopwatch.GetTimestamp();
            start.Set();
            Task.WhenAll(tasks).GetAwaiter().GetResult();
            long wallEnd = Stopwatch.GetTimestamp();
            MemorySnapshot after = MemorySnapshot.Capture();
            double elapsedMilliseconds = Milliseconds(wallStart, wallEnd);
            StatisticsSummary aggregate = Summarize(
                samples.SelectMany(values => values).ToArray(),
                allocations.SelectMany(values => values).ToArray());
            var workers = new WorkerMeasurement[workerCount];
            for (int worker = 0; worker < workerCount; worker++)
            {
                workers[worker] = new WorkerMeasurement(
                    worker, Summarize(samples[worker], allocations[worker]));
            }
            int operationCount = workerCount * options.ConcurrencyIterations;
            return new ConcurrencyMeasurement(
                "independent-sessions",
                workerCount,
                operationCount,
                elapsedMilliseconds,
                Throughput(operationCount, elapsedMilliseconds),
                aggregate,
                workers,
                before,
                after,
                workerCount * (options.WarmupIterations + options.ConcurrencyIterations));
        }
        finally
        {
            for (int worker = sessions.Length - 1; worker >= 0; worker--)
                sessions[worker]?.Dispose();
        }
    }

    private static void RunWorker(
        YoloSession session, InputImage input, YoloBox[] expectedBoxes,
        BenchmarkOptions options, double[] samples, long[] allocations,
        CountdownEvent ready, ManualResetEventSlim start, int worker)
    {
        for (int iteration = 0; iteration < options.WarmupIterations; iteration++)
        {
            YoloImage warmupImage = input.Decoded.AsImage();
            YoloBox[] warmupBoxes = session.Detect(
                in warmupImage, options.DetectionOptions);
            AssertExact(expectedBoxes, warmupBoxes,
                $"{input.Path} independent warmup worker {worker} iteration {iteration + 1}");
        }
        ready.Signal();
        start.Wait();
        for (int iteration = 0; iteration < options.ConcurrencyIterations; iteration++)
        {
            YoloImage image = input.Decoded.AsImage();
            long allocationStart = GC.GetAllocatedBytesForCurrentThread();
            long timestampStart = Stopwatch.GetTimestamp();
            YoloBox[] boxes = session.Detect(in image, options.DetectionOptions);
            long timestampEnd = Stopwatch.GetTimestamp();
            long allocationEnd = GC.GetAllocatedBytesForCurrentThread();
            AssertExact(expectedBoxes, boxes,
                $"{input.Path} independent worker {worker} iteration {iteration + 1}");
            samples[iteration] = Milliseconds(timestampStart, timestampEnd);
            allocations[iteration] = allocationEnd - allocationStart;
        }
    }

    private static void Restore(YoloPreprocessor preprocessor, YoloBox[] boxes,
        in YoloLetterbox letterbox)
    {
        for (int index = 0; index < boxes.Length; index++)
            boxes[index] = preprocessor.Restore(boxes[index], in letterbox);
    }

    private static BenchmarkOptions ParseOptions(string[] args)
    {
        var allowed = new HashSet<string>(StringComparer.Ordinal)
        {
            "--model", "--image", "--warmup", "--iterations",
            "--concurrency-iterations", "--concurrency", "--cpu-cap",
            "--confidence", "--iou", "--max-detections", "--output", "--backend",
            "--manifest",
        };
        var values = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        for (int index = 0; index < args.Length; index += 2)
        {
            if (index + 1 >= args.Length || !allowed.Contains(args[index]))
                throw new ArgumentException($"Unknown or incomplete benchmark argument '{args[index]}'.");
            string name = args[index];
            string value = args[index + 1];
            if (string.IsNullOrWhiteSpace(value))
                throw new ArgumentException($"Argument {name} cannot be blank.");
            if (!values.TryGetValue(name, out List<string>? occurrences))
            {
                occurrences = [];
                values.Add(name, occurrences);
            }
            if (!name.Equals("--image", StringComparison.Ordinal) && occurrences.Count != 0)
                throw new ArgumentException($"Argument {name} must appear exactly once.");
            occurrences.Add(value);
        }

        string model = Required(values, "--model");
        string manifest = Required(values, "--manifest");
        string[] imagePaths = MultipleRequired(values, "--image");
        if (imagePaths.Length > MaximumImages)
            throw new ArgumentException($"Argument --image is limited to {MaximumImages} occurrences.");
        int warmup = ParseInteger(values, "--warmup", 3, 0, MaximumWarmups);
        int iterations = ParseInteger(
            values, "--iterations", 20, 1, MaximumIterations);
        int concurrencyIterations = ParseInteger(
            values, "--concurrency-iterations", 10, 1, MaximumIterations);
        int cpuConcurrency = ParseInteger(
            values, "--cpu-cap", Math.Min(2, Environment.ProcessorCount), 1,
            Math.Max(1, Environment.ProcessorCount));
        int[] workerCounts = ParseWorkerCounts(values, "--concurrency", [1, 2]);
        float confidence = ParseSingle(values, "--confidence", 0.25f, 0, 1);
        float iou = ParseSingle(values, "--iou", 0.45f, 0, 1);
        int maxDetections = ParseInteger(
            values, "--max-detections", 300, 1, YoloOptions.MaximumDetections);
        string? output = Optional(values, "--output");
        YoloBackend backend = YoloBackendParser.Parse(Optional(values, "--backend"));
        var detectionOptions = new YoloOptions
        {
            ConfidenceThreshold = confidence,
            IouThreshold = iou,
            MaxDetections = maxDetections,
        };
        detectionOptions.Validate();
        return new BenchmarkOptions(
            backend, model, manifest, imagePaths, warmup, iterations, concurrencyIterations,
            workerCounts, cpuConcurrency, detectionOptions, output);
    }

    private static string Required(
        Dictionary<string, List<string>> values, string name) =>
        Optional(values, name) ?? throw new ArgumentException(
            $"Missing required benchmark argument {name}.");

    private static string[] MultipleRequired(
        Dictionary<string, List<string>> values, string name) =>
        values.TryGetValue(name, out List<string>? occurrences) && occurrences.Count != 0
            ? occurrences.ToArray()
            : throw new ArgumentException($"Missing required benchmark argument {name}.");

    private static string? Optional(
        Dictionary<string, List<string>> values, string name) =>
        values.TryGetValue(name, out List<string>? occurrences) ? occurrences[0] : null;

    private static int ParseInteger(
        Dictionary<string, List<string>> values, string name, int defaultValue,
        int minimum, int maximum)
    {
        string? text = Optional(values, name);
        if (text is null)
            return defaultValue;
        if (!int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out int result) ||
            result < minimum || result > maximum)
            throw new ArgumentException(
                $"Argument {name} must be an integer in {minimum}..{maximum}.");
        return result;
    }

    private static float ParseSingle(
        Dictionary<string, List<string>> values, string name, float defaultValue,
        float minimum, float maximum)
    {
        string? text = Optional(values, name);
        if (text is null)
            return defaultValue;
        if (!float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture,
                out float result) || !float.IsFinite(result) || result < minimum || result > maximum)
            throw new ArgumentException(
                $"Argument {name} must be finite and in {minimum}..{maximum}.");
        return result;
    }

    private static int[] ParseWorkerCounts(
        Dictionary<string, List<string>> values, string name, int[] defaultValue)
    {
        string? text = Optional(values, name);
        if (text is null)
            return defaultValue;
        string[] parts = text.Split(',', StringSplitOptions.TrimEntries);
        if (parts.Length is 0 or > MaximumWorkers)
            throw new ArgumentException(
                $"Argument {name} must contain 1..{MaximumWorkers} worker counts.");
        var workerCounts = new List<int>(parts.Length);
        foreach (string part in parts)
        {
            if (!int.TryParse(part, NumberStyles.None, CultureInfo.InvariantCulture,
                    out int workerCount) || workerCount is < 1 or > MaximumWorkers)
                throw new ArgumentException(
                    $"Argument {name} entries must be integers in 1..{MaximumWorkers}.");
            if (workerCounts.Contains(workerCount))
                throw new ArgumentException($"Argument {name} cannot contain duplicate entries.");
            workerCounts.Add(workerCount);
        }
        return workerCounts.ToArray();
    }

    private static ModelDescription DescribeModel(string directory, YoloValidatedPackage package)
    {
        string fullDirectory = Path.GetFullPath(directory);
        if (!Directory.Exists(fullDirectory))
            throw new ArgumentException(
                $"YOLO model directory does not exist: {directory}", nameof(directory));
        string metadataPath = Path.Combine(fullDirectory, "meta.json");
        string labelsPath = Path.Combine(fullDirectory, "labels.txt");
        if (!File.Exists(metadataPath))
            throw new InvalidDataException("The model directory must contain meta.json.");
        byte[] metadataBytes = package.MetadataBytes;
        string metadataText = new UTF8Encoding(false, true).GetString(metadataBytes);
        YoloMeta metadata = package.Metadata;
        string onnxPath = Path.Combine(fullDirectory, metadata.OnnxName);
        if (!File.Exists(onnxPath))
            throw new InvalidDataException(
                $"The model directory does not contain '{metadata.OnnxName}'.");
        if (!File.Exists(labelsPath))
            throw new InvalidDataException("The model directory must contain labels.txt.");
        JsonNode metadataNode = JsonNode.Parse(metadataText) ??
            throw new InvalidDataException("meta.json did not contain a JSON value.");
        return new ModelDescription(
            fullDirectory,
            metadataPath,
            onnxPath,
            labelsPath,
            metadata,
            metadataNode.AsObject(),
            Sha256(metadataBytes),
            Sha256(package.OnnxBytes),
            Sha256(labelsPath),
            package.OnnxBytes.LongLength,
            metadata.Names.Length);
    }

    private static InputImage[] DescribeImages(
        string[] paths, YoloRealModelAcceptance.AcceptanceManifest acceptance)
    {
        var images = new InputImage[paths.Length];
        for (int index = 0; index < paths.Length; index++)
        {
            string fullPath = Path.GetFullPath(paths[index]);
            if (!File.Exists(fullPath))
                throw new ArgumentException($"YOLO image does not exist: {paths[index]}");
            byte[] encoded = ReadBoundedImage(fullPath, MaximumImageBytes);
            string hash = Sha256(encoded);
            YoloDecodedImage decoded = YoloImageDecoder.Load(encoded, CancellationToken.None);
            YoloRealModelAcceptance.AcceptanceCase acceptanceCase =
                YoloRealModelAcceptance.SelectCase(
                    acceptance, hash, decoded.Width, decoded.Height);
            images[index] = new InputImage(
                fullPath,
                hash,
                encoded.LongLength,
                decoded.Width,
                decoded.Height,
                decoded,
                acceptanceCase);
        }
        return images;
    }

    private static byte[] ReadBoundedImage(string path, int maximumBytes)
    {
        var file = new FileInfo(path);
        if (file.Length > maximumBytes)
            throw new ArgumentException($"YOLO image exceeds the {maximumBytes}-byte limit: {path}");

        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
            64 * 1024, FileOptions.SequentialScan);
        return ReadBoundedImageStream(stream, maximumBytes, path);
    }

    private static byte[] ReadBoundedImageStream(
        Stream stream, int maximumBytes, string path)
    {
        long originalLength = stream.Length;
        if (originalLength > maximumBytes)
            throw new ArgumentException($"YOLO image exceeds the {maximumBytes}-byte limit: {path}");
        byte[] bytes = new byte[checked((int)originalLength)];
        int offset = 0;
        while (offset < bytes.Length)
        {
            int read = stream.Read(bytes.AsSpan(offset, bytes.Length - offset));
            if (read == 0)
                throw new InvalidDataException("YOLO image changed while it was being read.");
            offset += read;
        }
        if (stream.ReadByte() != -1 || stream.Length != originalLength)
            throw new InvalidDataException("YOLO image changed while it was being read.");
        return bytes;
    }

    private static void ExpectReadFailure<T>(Action action, string message) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        catch (Exception error)
        {
            throw new InvalidOperationException(
                $"Expected {typeof(T).Name}: {message}", error);
        }
        throw new InvalidOperationException(message);
    }

    private static JsonObject BuildJson(BenchmarkReport report)
    {
        var imageResults = new JsonArray();
        foreach (ImageBenchmarkResult image in report.Images)
            imageResults.Add((JsonNode?)ImageJson(image));

        JsonArray workerCounts = new();
        foreach (int workerCount in report.Options.WorkerCounts)
            workerCounts.Add((JsonNode?)JsonValue.Create(workerCount));

        JsonObject model = new()
        {
            ["directory"] = ReportPathIdentifier(report.Model.DirectoryPath),
            ["metadataPath"] = ReportPathIdentifier(report.Model.MetadataPath),
            ["metadataSha256"] = report.Model.MetadataSha256,
            ["onnxPath"] = ReportPathIdentifier(report.Model.OnnxPath),
            ["onnxName"] = report.Model.Metadata.OnnxName,
            ["onnxBytes"] = report.Model.OnnxBytes,
            ["onnxSha256"] = report.Model.OnnxSha256,
            ["onnxSha256MatchesMetadata"] = report.Model.OnnxSha256.Equals(
                report.Model.Metadata.OnnxSha256, StringComparison.OrdinalIgnoreCase),
            ["labelsPath"] = ReportPathIdentifier(report.Model.LabelsPath),
            ["labelsSha256"] = report.Model.LabelsSha256,
            ["classCount"] = report.Model.ClassCount,
            ["inputShape"] = IntArrayJson(report.InputShape),
            ["outputShape"] = IntArrayJson(report.OutputShape),
            ["metadata"] = BuildPublicMetadata(report.Model.MetadataNode),
        };

        JsonObject benchmark = new()
        {
            ["warmupIterations"] = report.Options.WarmupIterations,
            ["measuredIterations"] = report.Options.MeasuredIterations,
            ["concurrencyIterationsPerWorker"] = report.Options.ConcurrencyIterations,
            ["independentSessionWorkerCounts"] = workerCounts,
            ["cpuConcurrencyCap"] = report.Options.CpuConcurrency,
            ["backend"] = YoloBackendParser.GetName(report.Options.Backend),
            ["confidenceThreshold"] = report.Options.DetectionOptions.ConfidenceThreshold,
            ["iouThreshold"] = report.Options.DetectionOptions.IouThreshold,
            ["maxDetections"] = report.Options.DetectionOptions.MaxDetections,
            ["timingSource"] = "Stopwatch.GetTimestamp wall-clock timestamps",
            ["timingScope"] = "Model load, image decode, session setup, and warmup are excluded.",
            ["allocationScope"] = "GC allocations on each operation's managed thread.",
            ["percentileMethod"] = "nearest-rank, sorted ascending",
        };
        if (report.Options.Backend == YoloBackend.Managed)
        {
            benchmark["cpuKernelMode"] = "auto";
            benchmark["allowFp32Accumulation"] = true;
            benchmark["fmaMode"] = "auto";
        }
        else if (report.Options.Backend == YoloBackend.OnnxRuntime)
        {
            benchmark["onnxRuntimePackage"] = "Microsoft.ML.OnnxRuntime";
            benchmark["onnxRuntimePackageVersion"] = report.OnnxRuntimePackageVersion;
            benchmark["onnxRuntimeNativeVersion"] = report.OnnxRuntimeVersion;
            benchmark["executionProvider"] = "CPUExecutionProvider";
            benchmark["executionMode"] = "sequential";
            benchmark["graphOptimizationLevel"] = "all";
            benchmark["intraOpNumThreads"] = report.Options.CpuConcurrency;
            benchmark["interOpNumThreads"] = 1;
            benchmark["maxSessions"] = Math.Max(4, report.Options.WorkerCounts.Max());
        }
        else
        {
            throw new ArgumentOutOfRangeException(nameof(report.Options.Backend));
        }

        return new JsonObject
        {
            ["schema"] = OutputSchema,
            ["benchmark"] = benchmark,
            ["acceptance"] = new JsonObject
            {
                ["manifestPath"] = ReportPathIdentifier(report.Options.ManifestPath),
                ["manifestSha256"] = report.Acceptance.Sha256,
                ["schema"] = report.Acceptance.Manifest.Schema,
                ["sourceSha256"] = report.Acceptance.Manifest.SourceSha256,
                ["onnxSha256"] = report.Acceptance.Manifest.OnnxSha256,
            },
            ["environment"] = report.Environment.ToJson(),
            ["model"] = model,
            ["images"] = imageResults,
        };
    }

    private static JsonObject BuildPublicMetadata(JsonObject metadata)
    {
        var result = new JsonObject();
        CopyEvidencePrimitive(metadata, result, "schema");
        CopyEvidencePrimitive(metadata, result, "task");
        CopyEvidenceArray(metadata, result, "names");
        result["source"] = BuildFileMetadata(metadata["source"] as JsonObject);
        result["onnx"] = BuildOnnxMetadata(metadata["onnx"] as JsonObject);
        result["export"] = BuildSelectedObject(metadata["export"] as JsonObject,
            "format", "imgsz", "opset", "dynamic", "simplify", "half", "end2end",
            "device", "nms", "precision");
        result["versions"] = BuildSelectedObject(metadata["versions"] as JsonObject,
            "ultralytics", "torch", "onnx");
        return result;
    }

    private static JsonObject BuildFileMetadata(JsonObject? source)
    {
        var result = new JsonObject();
        if (TryString(source, "name", out string? name))
            result["name"] = SafeEvidencePathIdentifier(name!);
        CopyEvidencePrimitive(source, result, "bytes");
        CopyEvidencePrimitive(source, result, "sha256");
        return result;
    }

    private static JsonObject BuildOnnxMetadata(JsonObject? source)
    {
        var result = BuildFileMetadata(source);
        result["inputs"] = BuildTensorMetadata(source?["inputs"] as JsonArray);
        result["outputs"] = BuildTensorMetadata(source?["outputs"] as JsonArray);
        result["opsets"] = BuildOpsetMetadata(source?["opsets"] as JsonArray);
        return result;
    }

    private static JsonArray BuildTensorMetadata(JsonArray? source)
    {
        var result = new JsonArray();
        if (source is null)
            return result;
        foreach (JsonNode? node in source)
        {
            if (node is not JsonObject tensor)
                continue;
            var item = new JsonObject();
            if (TryString(tensor, "name", out string? name))
                item["name"] = SafeEvidencePathIdentifier(name!);
            CopyEvidenceArray(tensor, item, "shape");
            CopyEvidencePrimitive(tensor, item, "elem_type");
            CopyEvidencePrimitive(tensor, item, "data_type");
            result.Add((JsonNode?)item);
        }
        return result;
    }

    private static JsonArray BuildOpsetMetadata(JsonArray? source)
    {
        var result = new JsonArray();
        if (source is null)
            return result;
        foreach (JsonNode? node in source)
        {
            if (node is not JsonObject opset)
                continue;
            var item = new JsonObject();
            CopyEvidencePrimitive(opset, item, "domain");
            CopyEvidencePrimitive(opset, item, "version");
            result.Add((JsonNode?)item);
        }
        return result;
    }

    private static JsonObject BuildSelectedObject(JsonObject? source, params string[] properties)
    {
        var result = new JsonObject();
        foreach (string property in properties)
        {
            if (source?[property] is JsonArray)
                CopyEvidenceArray(source, result, property);
            else
                CopyEvidencePrimitive(source, result, property);
        }
        return result;
    }

    private static void CopyEvidencePrimitive(
        JsonObject? source, JsonObject destination, string property)
    {
        if (source?[property] is JsonValue value)
        {
            if (value.TryGetValue(out string? text))
                destination[property] = IsSafeEvidenceString(text) ? text : "[redacted]";
            else
                destination[property] = value.DeepClone();
        }
    }

    private static void CopyEvidenceArray(
        JsonObject? source, JsonObject destination, string property)
    {
        if (source?[property] is not JsonArray array)
            return;
        var copy = new JsonArray();
        foreach (JsonNode? node in array)
        {
            if (node is not JsonValue value)
                continue;
            if (value.TryGetValue(out string? text))
                copy.Add((JsonNode?)JsonValue.Create(IsSafeEvidenceString(text) ? text : "[redacted]"));
            else
                copy.Add(value.DeepClone());
        }
        destination[property] = copy;
    }

    private static bool IsSafeEvidenceString(string value)
    {
        if (value.Any(character => char.IsControl(character) || character is '/' or '\\' or '@'))
            return false;
        if (value.Length >= 2 && char.IsAsciiLetter(value[0]) && value[1] == ':')
            return false;
        int schemeColon = value.IndexOf(':');
        if (schemeColon <= 0 || !char.IsAsciiLetter(value[0]))
            return true;
        for (int index = 1; index < schemeColon; index++)
        {
            char character = value[index];
            if (!char.IsAsciiLetterOrDigit(character) && character is not '+' and not '-' and not '.')
                return true;
        }
        return false;
    }

    private static string SafeEvidencePathIdentifier(string path)
    {
        string identifier = ReportPathIdentifier(path);
        return IsSafeEvidenceString(identifier) ? identifier : "[redacted]";
    }

    private static bool TryString(JsonObject? source, string property, out string? value)
    {
        value = null;
        return source?[property] is JsonValue node && node.TryGetValue(out value);
    }

    private static JsonObject ImageJson(ImageBenchmarkResult result)
    {
        var independent = new JsonArray();
        foreach (ConcurrencyMeasurement measurement in result.IndependentSessions)
            independent.Add((JsonNode?)ConcurrencyJson(measurement));

        return new JsonObject
        {
            ["path"] = ReportPathIdentifier(result.Input.Path),
            ["sha256"] = result.Input.Sha256,
            ["encodedBytes"] = result.Input.EncodedBytes,
            ["width"] = result.Input.Width,
            ["height"] = result.Input.Height,
            ["pipeline"] = new JsonObject
            {
                ["preprocessing"] = result.Pipeline.Preprocessing.ToJson(),
                ["onnxCpuInference"] = result.Pipeline.OnnxInference.ToJson(),
                ["postprocessingNms"] = result.Pipeline.Postprocessing.ToJson(),
                ["coordinateRestoration"] = result.Pipeline.CoordinateRestoration.ToJson(),
                ["postprocessingWork"] = new JsonObject
                {
                    ["proposalCount"] = result.Pipeline.ProposalCount,
                    ["nmsComparisonCount"] = result.Pipeline.NmsComparisonCount,
                    ["nmsComparisonBudget"] = result.Pipeline.NmsComparisonBudget,
                    ["retainedBoxes"] = result.Pipeline.RetainedBoxes,
                },
            },
            ["endToEndDetect"] = result.EndToEnd.Statistics.ToJson(),
            ["concurrency"] = new JsonObject
            {
                ["serial"] = ConcurrencyJson(result.Serial),
                ["independentSessions"] = independent,
            },
            ["correctness"] = new JsonObject
            {
                ["passed"] = true,
                ["comparison"] = "Exact YoloBox sequence equality after every repeated detect.",
                ["frozenReference"] = "Passed acceptance-manifest tolerances for every public Detect result.",
                ["checkedRuns"] = result.CorrectnessChecks,
                ["boxCount"] = result.ExpectedBoxes.Length,
                ["boxes"] = BoxesJson(result.ExpectedBoxes),
            },
        };
    }

    private static JsonObject ConcurrencyJson(ConcurrencyMeasurement result)
    {
        var workers = new JsonArray();
        foreach (WorkerMeasurement worker in result.Workers)
        {
            workers.Add((JsonNode?)new JsonObject
            {
                ["worker"] = worker.Worker,
                ["latency"] = worker.Statistics.ToJson(),
            });
        }
        return new JsonObject
        {
            ["mode"] = result.Mode,
            ["workerCount"] = result.WorkerCount,
            ["measuredOperations"] = result.OperationCount,
            ["wallMilliseconds"] = result.WallMilliseconds,
            ["throughputOperationsPerSecond"] = result.Throughput,
            ["latency"] = result.Aggregate.ToJson(),
            ["workers"] = workers,
            ["workingSetBeforeBytes"] = result.MemoryBefore.WorkingSetBytes,
            ["workingSetAfterBytes"] = result.MemoryAfter.WorkingSetBytes,
            ["managedMemoryBeforeBytes"] = result.MemoryBefore.ManagedBytes,
            ["managedMemoryAfterBytes"] = result.MemoryAfter.ManagedBytes,
            ["checkedRuns"] = result.CorrectnessChecks,
        };
    }

    private static JsonArray BoxesJson(IReadOnlyList<YoloBox> boxes)
    {
        var result = new JsonArray();
        foreach (YoloBox box in boxes)
        {
            result.Add((JsonNode?)new JsonObject
            {
                ["x"] = box.X,
                ["y"] = box.Y,
                ["width"] = box.Width,
                ["height"] = box.Height,
                ["classId"] = box.ClassId,
                ["className"] = box.ClassName,
                ["confidence"] = box.Confidence,
            });
        }
        return result;
    }

    private static JsonArray IntArrayJson(IReadOnlyList<int> values)
    {
        var result = new JsonArray();
        foreach (int value in values)
            result.Add((JsonNode?)JsonValue.Create(value));
        return result;
    }

    private static void PrintSummary(BenchmarkReport report, string? outputPath)
    {
        if (report.Options.Backend == YoloBackend.Managed)
        {
            Console.WriteLine(FormattableString.Invariant(
                $"YOLO benchmark schema={OutputSchema} model={report.Model.DirectoryPath} cpuCap={report.Options.CpuConcurrency} backend=managed fp32Accumulation=true fma=auto"));
        }
        else if (report.Options.Backend == YoloBackend.OnnxRuntime)
        {
            Console.WriteLine(FormattableString.Invariant(
                $"YOLO benchmark schema={OutputSchema} model={report.Model.DirectoryPath} backend=onnxruntime package=Microsoft.ML.OnnxRuntime/{report.OnnxRuntimePackageVersion} native={report.OnnxRuntimeVersion} provider=CPUExecutionProvider execution=sequential optimization=all intra={report.Options.CpuConcurrency} inter=1 cpuCap={report.Options.CpuConcurrency} maxSessions={Math.Max(4, report.Options.WorkerCounts.Max())}"));
        }
        else
        {
            throw new ArgumentOutOfRangeException(nameof(report.Options.Backend));
        }
        Console.WriteLine(FormattableString.Invariant(
            $"environment os={report.Environment.OsDescription} rid={report.Environment.RuntimeIdentifier} logicalProcessors={report.Environment.LogicalProcessorCount} runtime={report.Environment.FrameworkDescription}"));
        foreach (ImageBenchmarkResult result in report.Images)
        {
            Console.WriteLine(FormattableString.Invariant(
                $"image={Path.GetFileName(result.Input.Path)} size={result.Input.Width}x{result.Input.Height} boxes={result.ExpectedBoxes.Length} exactChecks={result.CorrectnessChecks}"));
            PrintPhase("preprocess", result.Pipeline.Preprocessing);
            PrintPhase("onnx-cpu", result.Pipeline.OnnxInference);
            PrintPhase("postprocess", result.Pipeline.Postprocessing);
            PrintPhase("restore", result.Pipeline.CoordinateRestoration);
            Console.WriteLine(FormattableString.Invariant(
                $"  nms comparisons={result.Pipeline.NmsComparisonCount} budget={result.Pipeline.NmsComparisonBudget} retained={result.Pipeline.RetainedBoxes}"));
            PrintPhase("public Detect", result.EndToEnd.Statistics);
            PrintConcurrency(result.Serial);
            foreach (ConcurrencyMeasurement measurement in result.IndependentSessions)
                PrintConcurrency(measurement);
        }
        if (outputPath is not null)
            Console.WriteLine(FormattableString.Invariant($"json={outputPath}"));
        Console.WriteLine("PASS YOLO real-model benchmark.");
    }

    private static void PrintPhase(string name, StatisticsSummary statistics)
    {
        Console.WriteLine(FormattableString.Invariant(
            $"  {name,-15} mean={statistics.MeanMilliseconds:F3}ms p50={statistics.P50Milliseconds:F3}ms p95={statistics.P95Milliseconds:F3}ms min={statistics.MinimumMilliseconds:F3}ms max={statistics.MaximumMilliseconds:F3}ms alloc={statistics.MeanAllocatedBytes:F1}B/op"));
    }

    private static void PrintConcurrency(ConcurrencyMeasurement result)
    {
        Console.WriteLine(FormattableString.Invariant(
            $"  {result.Mode,-19} workers={result.WorkerCount} throughput={result.Throughput:F2}ops/s p50={result.Aggregate.P50Milliseconds:F3}ms p95={result.Aggregate.P95Milliseconds:F3}ms wall={result.WallMilliseconds:F3}ms alloc={result.Aggregate.MeanAllocatedBytes:F1}B/op"));
    }

    private static StatisticsSummary Summarize(double[] samples, long[] allocations)
    {
        if (samples.Length == 0 || samples.Length != allocations.Length)
            throw new ArgumentException("Statistics require nonempty samples with matching allocations.");
        double[] sorted = samples.ToArray();
        Array.Sort(sorted);
        double total = 0;
        long totalAllocated = 0;
        for (int index = 0; index < samples.Length; index++)
        {
            if (samples[index] < 0 || !double.IsFinite(samples[index]))
                throw new ArgumentException("Statistics samples must be finite and nonnegative.");
            if (allocations[index] < 0)
                throw new ArgumentException("Allocation samples must be nonnegative.");
            total += samples[index];
            totalAllocated = checked(totalAllocated + allocations[index]);
        }
        return new StatisticsSummary(
            samples.Length,
            total / samples.Length,
            Percentile(sorted, 0.50),
            Percentile(sorted, 0.95),
            sorted[0],
            sorted[^1],
            totalAllocated,
            totalAllocated / (double)samples.Length,
            samples.ToArray(),
            allocations.ToArray());
    }

    private static double Percentile(double[] sorted, double percentile)
    {
        int index = checked((int)Math.Ceiling(sorted.Length * percentile)) - 1;
        return sorted[Math.Clamp(index, 0, sorted.Length - 1)];
    }

    private static double Milliseconds(long timestampStart, long timestampEnd) =>
        (timestampEnd - timestampStart) * 1000d / Stopwatch.Frequency;

    private static double Throughput(int operationCount, double milliseconds) =>
        operationCount * 1000d / milliseconds;

    private static string Sha256(string path)
    {
        using FileStream stream = File.OpenRead(path);
        return Convert.ToHexStringLower(SHA256.HashData(stream));
    }

    private static string Sha256(byte[] bytes) =>
        Convert.ToHexStringLower(SHA256.HashData(bytes));

    private static string ReportPathIdentifier(string path)
    {
        string normalized = path.Replace('\\', '/').TrimEnd('/');
        int separator = normalized.LastIndexOf('/');
        return separator < 0 ? normalized : normalized[(separator + 1)..];
    }

    private static void AssertExact(
        YoloBox[] expected, YoloBox[] actual, string description)
    {
        if (actual.Length != expected.Length)
        {
            throw new InvalidOperationException(
                $"{description}: expected {expected.Length} boxes, got {actual.Length}.");
        }
        for (int index = 0; index < expected.Length; index++)
        {
            if (actual[index] != expected[index])
            {
                throw new InvalidOperationException(
                    $"{description}: box {index} changed from {expected[index]} to {actual[index]}.");
            }
        }
    }

    private static void PrintUsage()
    {
        Console.WriteLine("Usage: dotnet run -c Release --project tests/Maomi.LLM.Yolo.Tests -- --benchmark --model <directory> --manifest <path> --image <path> [--image <path> ...] [options]");
        Console.WriteLine("Options: --backend managed|onnxruntime --warmup N --iterations N --concurrency-iterations N --concurrency 1,2 --cpu-cap N --confidence F --iou F --max-detections N --output path");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException($"Benchmark statistics assertion failed: {message}");
    }

    private static void CheckClose(double actual, double expected, string message)
    {
        Check(Math.Abs(actual - expected) < 1e-12, message);
    }

    private sealed class PostprocessWorkCounter : IYoloPostprocessCheckpoint
    {
        internal int DecodeCalls { get; private set; }
        internal int NmsCalls { get; private set; }

        public void Decode(int proposal) => DecodeCalls++;

        public void Nms(int selected, int candidate) => NmsCalls++;

        public void Result(int index) { }
    }

    private sealed class BoundedReadTestStream : Stream
    {
        private readonly MemoryStream _content;
        private readonly long[] _lengths;
        private int _lengthIndex;

        internal BoundedReadTestStream(byte[] content, params long[] lengths)
        {
            if (lengths.Length == 0)
                throw new ArgumentException("At least one observed length is required.");
            _content = new MemoryStream(content, writable: false);
            _lengths = lengths;
        }

        public override bool CanRead => true;
        public override bool CanSeek => true;
        public override bool CanWrite => false;
        public override long Length => _lengths[Math.Min(_lengthIndex++, _lengths.Length - 1)];
        public override long Position
        {
            get => _content.Position;
            set => _content.Position = value;
        }

        public override void Flush() { }

        public override int Read(byte[] buffer, int offset, int count) =>
            _content.Read(buffer, offset, count);

        public override int Read(Span<byte> buffer) => _content.Read(buffer);

        public override int ReadByte() => _content.ReadByte();

        public override long Seek(long offset, SeekOrigin origin) =>
            _content.Seek(offset, origin);

        public override void SetLength(long value) =>
            throw new NotSupportedException();

        public override void Write(byte[] buffer, int offset, int count) =>
            throw new NotSupportedException();

        protected override void Dispose(bool disposing)
        {
            if (disposing)
                _content.Dispose();
            base.Dispose(disposing);
        }
    }

    private sealed record BenchmarkOptions(
        YoloBackend Backend,
        string ModelDirectory,
        string ManifestPath,
        string[] ImagePaths,
        int WarmupIterations,
        int MeasuredIterations,
        int ConcurrencyIterations,
        int[] WorkerCounts,
        int CpuConcurrency,
        YoloOptions DetectionOptions,
        string? OutputPath);

    private sealed record ModelDescription(
        string DirectoryPath,
        string MetadataPath,
        string OnnxPath,
        string LabelsPath,
        YoloMeta Metadata,
        JsonObject MetadataNode,
        string MetadataSha256,
        string OnnxSha256,
        string LabelsSha256,
        long OnnxBytes,
        int ClassCount);

    private sealed record InputImage(
        string Path,
        string Sha256,
        long EncodedBytes,
        int Width,
        int Height,
        YoloDecodedImage Decoded,
        YoloRealModelAcceptance.AcceptanceCase AcceptanceCase);

    private sealed record BenchmarkReport(
        BenchmarkOptions Options,
        YoloRealModelAcceptance.AcceptanceManifestDocument Acceptance,
        ModelDescription Model,
        EnvironmentDescription Environment,
        IReadOnlyList<ImageBenchmarkResult> Images,
        int[] InputShape,
        int[] OutputShape,
        string? OnnxRuntimePackageVersion,
        string? OnnxRuntimeVersion);

    private sealed record ImageBenchmarkResult(
        InputImage Input,
        PipelineMeasurement Pipeline,
        EndToEndMeasurement EndToEnd,
        ConcurrencyMeasurement Serial,
        IReadOnlyList<ConcurrencyMeasurement> IndependentSessions,
        YoloBox[] ExpectedBoxes,
        int CorrectnessChecks);

    private sealed record PipelineMeasurement(
        StatisticsSummary Preprocessing,
        StatisticsSummary OnnxInference,
        StatisticsSummary Postprocessing,
        StatisticsSummary CoordinateRestoration,
        int ProposalCount,
        long NmsComparisonCount,
        long NmsComparisonBudget,
        int RetainedBoxes,
        int CorrectnessChecks);

    private sealed record EndToEndMeasurement(
        StatisticsSummary Statistics,
        int CorrectnessChecks);

    private sealed record WorkerMeasurement(
        int Worker,
        StatisticsSummary Statistics);

    private sealed record ConcurrencyMeasurement(
        string Mode,
        int WorkerCount,
        int OperationCount,
        double WallMilliseconds,
        double Throughput,
        StatisticsSummary Aggregate,
        IReadOnlyList<WorkerMeasurement> Workers,
        MemorySnapshot MemoryBefore,
        MemorySnapshot MemoryAfter,
        int CorrectnessChecks);

    private sealed record MemorySnapshot(long WorkingSetBytes, long ManagedBytes)
    {
        internal static MemorySnapshot Capture()
        {
            using Process process = Process.GetCurrentProcess();
            process.Refresh();
            return new MemorySnapshot(process.WorkingSet64, GC.GetTotalMemory(false));
        }
    }

    private sealed record StatisticsSummary(
        int Count,
        double MeanMilliseconds,
        double P50Milliseconds,
        double P95Milliseconds,
        double MinimumMilliseconds,
        double MaximumMilliseconds,
        long TotalAllocatedBytes,
        double MeanAllocatedBytes,
        double[] SamplesMilliseconds,
        long[] AllocationsBytes)
    {
        internal JsonObject ToJson()
        {
            var samples = new JsonArray();
            foreach (double sample in SamplesMilliseconds)
                samples.Add((JsonNode?)JsonValue.Create(sample));
            var allocations = new JsonArray();
            foreach (long allocation in AllocationsBytes)
                allocations.Add((JsonNode?)JsonValue.Create(allocation));
            return new JsonObject
            {
                ["samples"] = Count,
                ["meanMilliseconds"] = MeanMilliseconds,
                ["p50Milliseconds"] = P50Milliseconds,
                ["p95Milliseconds"] = P95Milliseconds,
                ["minimumMilliseconds"] = MinimumMilliseconds,
                ["maximumMilliseconds"] = MaximumMilliseconds,
                ["allocatedBytesTotal"] = TotalAllocatedBytes,
                ["allocatedBytesMean"] = MeanAllocatedBytes,
                ["samplesMilliseconds"] = samples,
                ["samplesAllocatedBytes"] = allocations,
            };
        }
    }

    private sealed record EnvironmentDescription(
        string OsDescription,
        string OsArchitecture,
        string ProcessArchitecture,
        string RuntimeIdentifier,
        string CpuDescription,
        int LogicalProcessorCount,
        string FrameworkDescription,
        string RuntimeVersion,
        bool ServerGc,
        string GcLatencyMode,
        long StopwatchFrequency,
        bool StopwatchHighResolution)
    {
        internal static EnvironmentDescription Capture() => new(
            RuntimeInformation.OSDescription,
            RuntimeInformation.OSArchitecture.ToString(),
            RuntimeInformation.ProcessArchitecture.ToString(),
            RuntimeInformation.RuntimeIdentifier,
            ReadCpuDescription(),
            Environment.ProcessorCount,
            RuntimeInformation.FrameworkDescription,
            Environment.Version.ToString(),
            System.Runtime.GCSettings.IsServerGC,
            System.Runtime.GCSettings.LatencyMode.ToString(),
            Stopwatch.Frequency,
            Stopwatch.IsHighResolution);

        internal JsonObject ToJson() => new()
        {
            ["osDescription"] = OsDescription,
            ["osArchitecture"] = OsArchitecture,
            ["processArchitecture"] = ProcessArchitecture,
            ["runtimeIdentifier"] = RuntimeIdentifier,
            ["cpuDescription"] = CpuDescription,
            ["logicalProcessorCount"] = LogicalProcessorCount,
            ["frameworkDescription"] = FrameworkDescription,
            ["runtimeVersion"] = RuntimeVersion,
            ["serverGc"] = ServerGc,
            ["gcLatencyMode"] = GcLatencyMode,
            ["stopwatchFrequency"] = StopwatchFrequency,
            ["stopwatchHighResolution"] = StopwatchHighResolution,
        };

        private static string ReadCpuDescription()
        {
            string? identifier = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER");
            if (!string.IsNullOrWhiteSpace(identifier))
                return identifier.Trim();
            if (OperatingSystem.IsWindows())
            {
                try
                {
                    using RegistryKey? processor = Registry.LocalMachine.OpenSubKey(
                        @"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
                    if (processor?.GetValue("ProcessorNameString") is string processorName &&
                        !string.IsNullOrWhiteSpace(processorName))
                        return processorName.Trim();
                }
                catch (System.Security.SecurityException)
                {
                }
            }
            if (OperatingSystem.IsLinux() && File.Exists("/proc/cpuinfo"))
            {
                foreach (string line in File.ReadLines("/proc/cpuinfo"))
                {
                    string[] pair = line.Split(':', 2, StringSplitOptions.TrimEntries);
                    if (pair.Length == 2 &&
                        (pair[0].Equals("model name", StringComparison.OrdinalIgnoreCase) ||
                         pair[0].Equals("Hardware", StringComparison.OrdinalIgnoreCase)))
                        return pair[1];
                }
            }
            return RuntimeInformation.ProcessArchitecture.ToString();
        }
    }
}
