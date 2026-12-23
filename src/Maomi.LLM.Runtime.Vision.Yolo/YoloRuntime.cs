using System.Buffers;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Onnx;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

public static class YoloRuntime
{
    private const int HashBufferBytes = 64 * 1024;
    private const long ParseReservationBytes = 16L << 20;
    private const long ResidentOverheadBytes = 8L << 20;

    public static YoloModel Load(string directory, CancellationToken cancellationToken = default)
        => LoadCore(directory, CreateDefaultEngineOptions(), null, cancellationToken);

    public static YoloModel LoadShared(string directory, MemoryBudget sharedBudget,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sharedBudget);
        var options = CreateDefaultEngineOptions() with
        {
            MaxControlledBytes = sharedBudget.CapacityBytes,
            MaxSessions = sharedBudget.SessionCapacity,
            MaxCpuConcurrency = sharedBudget.CpuScheduler.MaxConcurrency,
            MaxQueuedCompute = sharedBudget.CpuScheduler.MaxQueuedOperations,
        };
        return LoadCore(directory, options, sharedBudget, cancellationToken);
    }

    internal static YoloModel LoadWithOptions(string directory, EngineOptions options,
        CancellationToken cancellationToken = default)
        => LoadCore(directory, options, null, cancellationToken);

    internal static YoloModel LoadWithOptions(string directory, EngineOptions options,
        MemoryBudget sharedBudget, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(sharedBudget);
        return LoadCore(directory, options, sharedBudget, cancellationToken);
    }

    private static YoloModel LoadCore(string directory, EngineOptions options,
        MemoryBudget? sharedBudget, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(options);
        var loader = new ModelLoader(options, sharedBudget);
        bool ownsScheduler = sharedBudget is null;
        MemoryReservation? resident = null;
        MemoryReservation? expansion = null;
        bool ReserveExpansion(int bytes)
        {
            try
            {
                // Loading already holds the parsing allowance. Check that replacing
                // it with one session still fits, including any other live models.
                using var headroom = loader.Budget.Reserve(YoloV8Plan.SessionBytes - ParseReservationBytes);
                expansion = loader.Budget.Reserve(bytes);
                return true;
            }
            catch (EngineException error) when (error.Code == EngineError.BudgetExceeded)
            {
                return false;
            }
        }
        OnnxModel? graph = null;
        try
        {
            using MemoryReservation parse = loader.Budget.Reserve(ParseReservationBytes);
            YoloValidatedPackage package = ValidatePackage(
                directory,
                options.ExpectedModelSha256,
                length => resident = loader.Budget.Reserve(checked(length + ResidentOverheadBytes)),
                cancellationToken);
            cancellationToken.ThrowIfCancellationRequested();
            MemoryReservation transfer = resident ??
                throw new InvalidOperationException("The ONNX resident reservation was not created.");
            // Generic x64 AOT can expose only SSE2 even on an AVX2-capable host.
            // Explicit scalar, disabled FMA and strict accumulation retain the generic graph.
            bool autoSimd = Sse2.IsSupported && options.CpuKernels is
                { Mode: CpuKernelMode.Auto, Fma: FmaMode.Auto, AllowFp32Accumulation: true };
            if ((loader.Kernels.UsesFp32Fma || autoSimd) &&
                YoloV8Plan.TryCompile(package, cancellationToken, ReserveExpansion,
                    options.CpuKernels.Mode == CpuKernelMode.Auto && loader.Kernels.UsesFp32Fma) is { } plan)
            {
                // The original image stays in the resident reservation during packing.
                // The 16 MiB parse allowance covers the 12,607,552 learned bytes.
                // Winograd's additional coefficients have their own reservation.
                var specialized = new YoloV8InferenceModel(plan, loader, transfer, expansion, ownsScheduler);
                ValidateInference(specialized, package.Metadata);
                cancellationToken.ThrowIfCancellationRequested();
                var model = new YoloModel(specialized, package.Metadata);
                resident = null;
                return model;
            }
            resident = null;
            graph = OnnxLoaderExtensions.CompileImage(loader, package.OnnxBytes, [1, 3, 640, 640],
                transfer, parse.Bytes, null, cancellationToken);
            ValidateGraph(graph, package.Metadata);
            cancellationToken.ThrowIfCancellationRequested();
            var inference = new ManagedYoloInferenceModel(graph, loader, ownsScheduler);
            graph = null;
            return new YoloModel(inference, package.Metadata);
        }
        catch
        {
            try
            {
                graph?.Dispose();
            }
            finally
            {
                try
                {
                    expansion?.Dispose();
                    resident?.Dispose();
                }
                finally
                {
                    if (ownsScheduler)
                        loader.CpuScheduler.Dispose();
                }
            }
            throw;
        }
    }

    internal static YoloModel LoadWithFactory(string directory, string? expectedModelSha256,
        Func<YoloValidatedPackage, IYoloInferenceModel> factory,
        CancellationToken cancellationToken = default)
        => LoadWithFactory(
            ReadValidatedPackage(directory, expectedModelSha256, cancellationToken),
            factory,
            cancellationToken);

    internal static YoloModel LoadWithFactory(YoloValidatedPackage package,
        Func<YoloValidatedPackage, IYoloInferenceModel> factory,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(factory);
        ArgumentNullException.ThrowIfNull(package);
        IYoloInferenceModel? inference = null;
        try
        {
            inference = factory(package) ??
                throw new InvalidOperationException("The YOLO inference factory returned null.");
            ValidateInference(inference, package.Metadata);
            cancellationToken.ThrowIfCancellationRequested();
            var model = new YoloModel(inference, package.Metadata);
            inference = null;
            return model;
        }
        catch
        {
            inference?.Dispose();
            throw;
        }
    }

    internal static YoloValidatedPackage ReadValidatedPackage(string directory,
        string? expectedModelSha256, CancellationToken cancellationToken = default) =>
        ValidatePackage(directory, expectedModelSha256, cancellationToken);

    private static YoloValidatedPackage ValidatePackage(string directory,
        string? expectedModelSha256, CancellationToken cancellationToken) =>
        ValidatePackage(directory, expectedModelSha256, null, cancellationToken);

    private static YoloValidatedPackage ValidatePackage(string directory,
        string? expectedModelSha256, Action<long>? beforeRead,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(directory);
        cancellationToken.ThrowIfCancellationRequested();

        string directoryPath = GetDirectoryPath(directory);
        string metaPath = Path.Combine(directoryPath, "meta.json");
        if (!File.Exists(metaPath))
            throw new ArgumentException("The local model directory must contain meta.json.", nameof(directory));

        byte[] metadataBytes = ReadRequiredMeta(metaPath, directory, cancellationToken);
        YoloMeta metadata = YoloMeta.Parse(metadataBytes, cancellationToken);
        ValidateLabels(directoryPath, metadata.Names, cancellationToken);

        string onnxPath = ResolveOnnxPath(directoryPath, metadata.OnnxName);
        if (expectedModelSha256 is not null &&
            !expectedModelSha256.Equals(metadata.OnnxSha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("The expected model SHA-256 does not match meta.json.");
        using FileStream stream = OpenOnnx(onnxPath, metadata, cancellationToken);
        beforeRead?.Invoke(stream.Length);
        byte[] onnxBytes = ReadVerifiedOnnx(stream, metadata, cancellationToken);
        return new(onnxBytes, metadata, metadataBytes);
    }

    private static string GetDirectoryPath(string directory)
    {
        string fullPath;
        try { fullPath = Path.GetFullPath(directory); }
        catch (Exception error) when (error is ArgumentException or IOException or NotSupportedException)
        {
            throw new ArgumentException("Expected a valid local model directory.", nameof(directory), error);
        }

        if (!Directory.Exists(fullPath))
            throw new ArgumentException($"Local YOLO model directory does not exist: {directory}", nameof(directory));
        return fullPath;
    }

    private static byte[] ReadRequiredMeta(string path, string directory, CancellationToken cancellationToken)
    {
        try
        {
            ValidateRegularFile(path, "meta.json");
            return ReadBounded(path, YoloMeta.MaximumMetadataBytes, "meta.json", cancellationToken);
        }
        catch (Exception error) when (error is FileNotFoundException or DirectoryNotFoundException)
        {
            throw new ArgumentException("The local model directory must contain meta.json.", nameof(directory), error);
        }
    }

    private static byte[] ReadBounded(string path, int maximumBytes, string description, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
                4096, FileOptions.SequentialScan);
            long length = stream.Length;
            if (length > maximumBytes)
                throw new InvalidDataException($"{description} exceeds the {maximumBytes}-byte limit.");

            byte[] data = new byte[checked((int)length)];
            int offset = 0;
            while (offset < data.Length)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int read = stream.Read(data.AsSpan(offset, data.Length - offset));
                if (read == 0)
                    throw new InvalidDataException($"{description} changed while it was being read.");
                offset += read;
            }

            cancellationToken.ThrowIfCancellationRequested();
            if (stream.ReadByte() != -1 || stream.Length != length)
                throw new InvalidDataException($"{description} changed while it was being read.");
            return data;
        }
        catch (Exception error) when (error is IOException && error is not FileNotFoundException and not DirectoryNotFoundException)
        {
            throw new InvalidDataException($"Unable to read {description}.", error);
        }
    }

    private static void ValidateLabels(string directory, string[] names, CancellationToken cancellationToken)
    {
        string labelsPath = Path.Combine(directory, "labels.txt");
        if (!File.Exists(labelsPath))
            throw new InvalidDataException("The local model directory must contain labels.txt.");
        try
        {
            ValidateRegularFile(labelsPath, "labels.txt");
            byte[] bytes = ReadBounded(labelsPath, YoloMeta.MaximumLabelsBytes, "labels.txt", cancellationToken);
            string labelsText;
            try { labelsText = new UTF8Encoding(false, true).GetString(bytes); }
            catch (DecoderFallbackException error)
            {
                throw new InvalidDataException("labels.txt is not valid UTF-8.", error);
            }

            var labels = new List<string>(names.Length);
            using var reader = new StringReader(labelsText);
            while (reader.ReadLine() is { } label)
            {
                cancellationToken.ThrowIfCancellationRequested();
                labels.Add(label);
                if (labels.Count > names.Length)
                    throw new InvalidDataException("labels.txt has a different line count than metadata names.");
            }
            if (labels.Count != names.Length)
                throw new InvalidDataException("labels.txt has a different line count than metadata names.");
            for (int index = 0; index < names.Length; index++)
            {
                if (!labels[index].Equals(names[index], StringComparison.Ordinal))
                    throw new InvalidDataException($"labels.txt does not match metadata name at line {index + 1}.");
            }
        }
        catch (Exception error) when (error is FileNotFoundException or DirectoryNotFoundException)
        {
            throw new InvalidDataException("The local model directory must contain labels.txt.", error);
        }
    }

    private static string ResolveOnnxPath(string directory, string name)
    {
        if (name.Length is 0 or > 255 || name is "." or ".." ||
            name.IndexOf('/') >= 0 || name.IndexOf('\\') >= 0 || name.IndexOf(':') >= 0 ||
            Path.IsPathRooted(name) || name.IndexOfAny(Path.GetInvalidFileNameChars()) >= 0)
            throw new InvalidDataException("ONNX metadata name must be a simple filename inside the model directory.");

        string path = Path.GetFullPath(Path.Combine(directory, name));
        string relative = Path.GetRelativePath(directory, path);
        if (Path.IsPathRooted(relative) || relative.Equals("..", StringComparison.Ordinal) ||
            relative.StartsWith(".." + Path.DirectorySeparatorChar, StringComparison.Ordinal) ||
            relative.StartsWith(".." + Path.AltDirectorySeparatorChar, StringComparison.Ordinal))
            throw new InvalidDataException("ONNX metadata name escapes the model directory.");
        if (!File.Exists(path))
            throw new InvalidDataException($"The model directory does not contain the ONNX file '{name}'.");
        try { ValidateRegularFile(path, name); }
        catch (Exception error) when (error is FileNotFoundException or DirectoryNotFoundException)
        {
            throw new InvalidDataException($"The model directory does not contain the ONNX file '{name}'.", error);
        }
        return path;
    }

    private static FileStream OpenOnnx(string path, YoloMeta metadata,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        FileStream stream;
        try
        {
            stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
                HashBufferBytes, FileOptions.SequentialScan);
        }
        catch (Exception error) when (error is FileNotFoundException or DirectoryNotFoundException)
        {
            throw new InvalidDataException("The ONNX file disappeared before it could be opened.", error);
        }
        catch (IOException error)
        {
            throw new InvalidDataException("Unable to open the ONNX file without shared write access.", error);
        }

        try
        {
            if (stream.Length > YoloMeta.MaximumOnnxBytes)
                throw new InvalidDataException("ONNX file exceeds the Runtime.Onnx 512 MiB limit.");
            if (stream.Length != metadata.OnnxBytes)
                throw new InvalidDataException(
                    $"ONNX byte count mismatch: expected {metadata.OnnxBytes}, found {stream.Length}.");
            return stream;
        }
        catch
        {
            stream.Dispose();
            throw;
        }
    }

    private static byte[] ReadVerifiedOnnx(FileStream stream, YoloMeta metadata,
        CancellationToken cancellationToken)
    {
        long originalLength = stream.Length;
        byte[] data = GC.AllocateUninitializedArray<byte>(checked((int)originalLength));
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        int offset = 0;
        try
        {
            stream.Position = 0;
            while (offset < data.Length)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int read = stream.Read(data.AsSpan(offset, Math.Min(HashBufferBytes, data.Length - offset)));
                if (read == 0)
                    throw new InvalidDataException("ONNX file changed during integrity verification.");
                hash.AppendData(data.AsSpan(offset, read));
                offset += read;
            }
            cancellationToken.ThrowIfCancellationRequested();
            if (stream.ReadByte() != -1 || stream.Length != originalLength || offset != originalLength)
                throw new InvalidDataException("ONNX file changed during integrity verification.");
            byte[] actual = hash.GetHashAndReset();
            byte[] expected = Convert.FromHexString(metadata.OnnxSha256);
            if (!actual.AsSpan().SequenceEqual(expected))
                throw new InvalidDataException("ONNX SHA-256 does not match meta.json.");
            return data;
        }
        catch (Exception error) when (error is IOException && error is not FileNotFoundException and not DirectoryNotFoundException)
        {
            throw new InvalidDataException("Unable to verify ONNX file integrity.", error);
        }
    }

    private static void ValidateGraph(OnnxModel graph, YoloMeta metadata)
    {
        if (graph.Opset != metadata.Opset)
            throw new InvalidDataException("YOLO ONNX graph opset does not match meta.json.");
        int[] expectedInput = [1, 3, 640, 640];
        if (graph.Input.Source != Maomi.LLM.Runtime.Execution.TensorSource.Input ||
            !graph.Input.Shape.ToArray().AsSpan().SequenceEqual(expectedInput))
            throw new NotSupportedException("YOLO ONNX input must have shape [1,3,640,640].");
        if (!graph.Input.Shape.ToArray().AsSpan().SequenceEqual(metadata.InputShape))
            throw new InvalidDataException("YOLO ONNX graph input shape does not match meta.json.");
        int[] outputShape = graph.Output.Shape.ToArray();
        if (!outputShape.AsSpan().SequenceEqual(metadata.OutputShape))
            throw new InvalidDataException("YOLO ONNX graph output shape does not match meta.json.");
        try
        {
            YoloOutput.SelectLayout(outputShape, metadata.Names.Length);
        }
        catch (Exception error) when (error is InvalidDataException or NotSupportedException)
        {
            throw new NotSupportedException(
                $"YOLO ONNX output is not a supported FP32 detection layout for {metadata.Names.Length} classes.", error);
        }
    }

    private static void ValidateInference(IYoloInferenceModel inference, YoloMeta metadata)
    {
        if (inference.Opset is int opset && opset != metadata.Opset)
            throw new InvalidDataException("YOLO ONNX graph opset does not match meta.json.");
        int[] expectedInput = [1, 3, 640, 640];
        if (!inference.InputShape.AsSpan().SequenceEqual(expectedInput))
            throw new NotSupportedException("YOLO ONNX input must have shape [1,3,640,640].");
        if (!inference.InputShape.AsSpan().SequenceEqual(metadata.InputShape))
            throw new InvalidDataException("YOLO ONNX graph input shape does not match meta.json.");
        if (!inference.OutputShape.AsSpan().SequenceEqual(metadata.OutputShape))
            throw new InvalidDataException("YOLO ONNX graph output shape does not match meta.json.");
        try
        {
            YoloOutput.SelectLayout(inference.OutputShape, metadata.Names.Length);
        }
        catch (Exception error) when (error is InvalidDataException or NotSupportedException)
        {
            throw new NotSupportedException(
                $"YOLO ONNX output is not a supported FP32 detection layout for {metadata.Names.Length} classes.", error);
        }
    }

    private static EngineOptions CreateDefaultEngineOptions() => new()
    {
        MaxControlledBytes = 512L << 20,
        MaxSessions = 4,
        MaxCpuConcurrency = Math.Min(4, Environment.ProcessorCount),
        CpuKernels = new() { AllowFp32Accumulation = true },
    };

    private static void ValidateRegularFile(string path, string name)
    {
        FileAttributes attributes = File.GetAttributes(path);
        if ((attributes & (FileAttributes.Directory | FileAttributes.ReparsePoint)) != 0)
            throw new InvalidDataException($"'{name}' must be a regular file inside the model directory.");
    }
}
