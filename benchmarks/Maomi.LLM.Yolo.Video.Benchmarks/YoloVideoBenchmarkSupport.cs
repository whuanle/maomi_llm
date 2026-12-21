using System.Diagnostics;
using System.IO.Compression;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Numerics;
using System.Runtime;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Xml;
using Microsoft.Win32;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal sealed class YoloVideoBenchmarkSupport : IDisposable
{
    private const string PackageFileName =
        "Maomi.LLM.Runtime.Vision.Video.FFmpeg.0.1.5.nupkg";
    private readonly FfmpegNativeLifetime _nativeLifetime;
    private readonly YoloVideoBenchmarkFixture[] _fixtures;

    private YoloVideoBenchmarkSupport(
        FfmpegNativeLifetime nativeLifetime,
        YoloVideoBenchmarkFixture[] fixtures,
        YoloVideoSourceEvidence source,
        YoloVideoRuntimeEvidence runtime,
        YoloVideoModelEvidence model)
    {
        _nativeLifetime = nativeLifetime;
        _fixtures = fixtures;
        Source = source;
        Runtime = runtime;
        Model = model;
    }

    internal YoloVideoSourceEvidence Source { get; }
    internal YoloVideoRuntimeEvidence Runtime { get; }
    internal YoloVideoModelEvidence Model { get; }
    internal IReadOnlyList<YoloVideoBenchmarkFixture> Fixtures => _fixtures;

    internal static YoloVideoBenchmarkSupport Open(
        string modelDirectory,
        bool requireFixtureModelBinding = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDirectory);
        string fixtureRoot = Path.Combine(AppContext.BaseDirectory, "fixtures", "video");
        string evidenceRoot = Path.Combine(AppContext.BaseDirectory, "evidence");
        string ffmpegRoot = Path.Combine(AppContext.BaseDirectory, "ffmpeg");
        VendorProfile vendor = VendorProfile.ForHost();
        string nativeRoot = Path.Combine(
            ffmpegRoot, "runtimes", vendor.RuntimeIdentifier, "native");
        string sourceLockPath = Path.Combine(evidenceRoot, vendor.SourceLockFileName);
        string vendorManifestPath = Path.Combine(nativeRoot, "FFMPEG-VENDOR-MANIFEST.json");
        Require(File.Exists(sourceLockPath), "The copied FFmpeg source lock is present.");
        Require(File.Exists(vendorManifestPath), "The copied FFmpeg vendor manifest is present.");
        Require(Directory.Exists(fixtureRoot), "The frozen video fixture directory is present.");

        FfmpegNativeLifetime lifetime = FfmpegNativeLibrary.Initialize(
            ffmpegRoot, vendor.RuntimeIdentifier);
        try
        {
            YoloVideoModelEvidence model = LoadModelEvidence(modelDirectory);
            YoloVideoBenchmarkFixture[] fixtures =
            [
                YoloVideoBenchmarkFixture.Load(
                    fixtureRoot, "h264-1080p", model, requireFixtureModelBinding),
                YoloVideoBenchmarkFixture.Load(
                    fixtureRoot, "h265-1080p", model, requireFixtureModelBinding),
            ];
            YoloVideoSourceEvidence source = LoadSourceEvidence(
                sourceLockPath, vendorManifestPath, nativeRoot, vendor);
            YoloVideoRuntimeEvidence runtime = LoadRuntimeEvidence(vendor);
            return new(lifetime, fixtures, source, runtime, model);
        }
        catch
        {
            lifetime.Dispose();
            throw;
        }
    }

    internal YoloVideoBenchmarkFixture Fixture(string codec) =>
        _fixtures.Single(item => item.Codec == codec);

    internal YoloVideoFixtureEvidence[] FixtureEvidence(params string[] codecs) => codecs
        .Select(Fixture)
        .Select(item => new YoloVideoFixtureEvidence
        {
            Codec = item.Codec,
            MediaPath = item.MediaPath,
            MediaLength = item.MediaLength,
            MediaSha256 = item.MediaSha256,
            ManifestLength = item.ManifestLength,
            ManifestSha256 = item.ManifestSha256,
            FrameCount = item.Frames.Length,
        })
        .ToArray();

    internal static FfmpegVideoOptions SourceOptions(
        YoloVideoBenchmarkFixture fixture) => new()
    {
        MaximumWidth = fixture.MaximumWidth,
        MaximumHeight = fixture.MaximumHeight,
        MaximumFrameBytes = fixture.MaximumFrameBytes,
        DecoderThreads = fixture.DecoderThreads,
    };

    internal static YoloVideoOwnershipEvidence CaptureOwnership(
        YoloVideoStatistics statistics) => new()
    {
        PeakOwnedFrames = statistics.PeakOwnedFrames,
        PeakOwnedBytes = statistics.PeakOwnedBytes,
        CurrentOwnedFrames = statistics.CurrentOwnedFrames,
        CurrentOwnedBytes = statistics.CurrentOwnedBytes,
    };

    internal static YoloVideoOwnershipEvidence CaptureOwnership(
        IReadOnlyList<YoloVideoStatistics> statistics)
    {
        int peakFrames = 0;
        long peakBytes = 0;
        int currentFrames = 0;
        long currentBytes = 0;
        foreach (YoloVideoStatistics item in statistics)
        {
            peakFrames = checked(peakFrames + item.PeakOwnedFrames);
            peakBytes = checked(peakBytes + item.PeakOwnedBytes);
            currentFrames = checked(currentFrames + item.CurrentOwnedFrames);
            currentBytes = checked(currentBytes + item.CurrentOwnedBytes);
        }
        return new()
        {
            PeakOwnedFrames = peakFrames,
            PeakOwnedBytes = peakBytes,
            CurrentOwnedFrames = currentFrames,
            CurrentOwnedBytes = currentBytes,
        };
    }

    internal static YoloVideoPhaseEvidence VideoPhases(
        YoloVideoPhaseObserver observer) => VideoPhases([observer]);

    internal static YoloVideoPhaseEvidence VideoPhases(
        IReadOnlyList<YoloVideoPhaseObserver> observers)
    {
        long[][] combined = new long[observers.Count][];
        for (int stream = 0; stream < observers.Count; stream++)
        {
            long[] preprocess = observers[stream].PreprocessTicks;
            long[] borrowed = observers[stream].BorrowedTicks;
            if (preprocess.Length != borrowed.Length)
                throw new InvalidOperationException(
                    "Borrowed-view and preprocess phase arrays differ in length.");
            combined[stream] = new long[preprocess.Length];
            for (int frame = 0; frame < preprocess.Length; frame++)
                combined[stream][frame] = checked(preprocess[frame] + borrowed[frame]);
        }
        return new()
        {
            DemuxDecodeTicks = Concat(observers.Select(item => item.DemuxDecodeTicks)),
            ConvertTicks = Concat(observers.Select(item => item.ConvertTicks)),
            QueueWaitAndAgeTicks = Concat(
                observers.Select(item => item.QueueWaitAndAgeTicks)),
            BorrowedAndPreprocessTicks = Concat(combined),
            InferenceTicks = Concat(observers.Select(item => item.InferenceTicks)),
            PostprocessTicks = Concat(observers.Select(item => item.PostprocessTicks)),
        };
    }

    internal static YoloVideoYoloPhaseEvidence DirectPhases(
        YoloVideoPhaseObserver observer) => new()
    {
        PreprocessTicks = observer.PreprocessTicks,
        InferenceTicks = observer.InferenceTicks,
        PostprocessTicks = observer.PostprocessTicks,
    };

    internal static YoloVideoWorkingSetEvidence WorkingSet(
        long baseline, long end) => new()
    {
        BaselineBytes = baseline,
        PeakBytes = Math.Max(end, Process.GetCurrentProcess().PeakWorkingSet64),
        EndBytes = end,
    };

    internal static long CurrentWorkingSet()
    {
        using Process process = Process.GetCurrentProcess();
        process.Refresh();
        return process.WorkingSet64;
    }

    internal static void VerifyBoxes(
        IReadOnlyList<YoloBox> actual,
        IReadOnlyList<YoloVideoExpectedBox> expected,
        string description)
    {
        Require(actual.Count == expected.Count, description + " box count.");
        for (int index = 0; index < expected.Count; index++)
        {
            YoloBox box = actual[index];
            YoloVideoExpectedBox frozen = expected[index];
            Require(
                Math.Abs(box.X - frozen.X) <= frozen.XTolerance &&
                Math.Abs(box.Y - frozen.Y) <= frozen.YTolerance &&
                Math.Abs(box.Width - frozen.Width) <= frozen.WidthTolerance &&
                Math.Abs(box.Height - frozen.Height) <= frozen.HeightTolerance &&
                box.ClassId == frozen.ClassId &&
                box.ClassName == frozen.ClassName &&
                Math.Abs(box.Confidence - frozen.Confidence) <=
                    frozen.ConfidenceTolerance,
                description + " ordered box " + index + ".");
        }
    }

    internal static void VerifyBoxesExact(
        IReadOnlyList<YoloBox> actual,
        IReadOnlyList<YoloBox> expected,
        string description)
    {
        Require(actual.Count == expected.Count, description + " box count.");
        for (int index = 0; index < expected.Count; index++)
            Require(actual[index] == expected[index], description + " ordered box " + index + ".");
    }

    public void Dispose() => _nativeLifetime.Dispose();

    internal static void Require(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException(message);
    }

    private static YoloVideoModelEvidence LoadModelEvidence(string modelDirectory)
    {
        string fullDirectory = Path.GetFullPath(modelDirectory);
        string metaPath = Path.Combine(fullDirectory, "meta.json");
        Require(File.Exists(metaPath), "The model directory contains meta.json.");
        using JsonDocument metadata = JsonDocument.Parse(File.ReadAllBytes(metaPath));
        JsonElement onnx = metadata.RootElement.GetProperty("onnx");
        string name = onnx.GetProperty("name").GetString()!;
        Require(name == Path.GetFileName(name), "The ONNX model name is a simple filename.");
        long expectedLength = onnx.GetProperty("bytes").GetInt64();
        string expectedHash = onnx.GetProperty("sha256").GetString()!;
        string onnxPath = Path.Combine(fullDirectory, name);
        Require(File.Exists(onnxPath), "The ONNX model path exists.");
        FileInfo info = new(onnxPath);
        string hash = HashFile(onnxPath);
        Require(info.Length == expectedLength &&
            hash.Equals(expectedHash, StringComparison.OrdinalIgnoreCase),
            "The ONNX model length and hash match meta.json.");
        return new()
        {
            Path = onnxPath,
            Length = info.Length,
            Sha256 = hash,
        };
    }

    private static YoloVideoSourceEvidence LoadSourceEvidence(
        string sourceLockPath,
        string vendorManifestPath,
        string nativeRoot,
        VendorProfile vendor)
    {
        string packagePath = ResolvePackagePath();
        Require(HashFile(sourceLockPath).Equals(
            vendor.SourceLockSha256, StringComparison.Ordinal),
            "The executed FFmpeg source lock is the approved input.");
        PackageIdentity package = ReadPackageIdentity(
            packagePath, vendorManifestPath, nativeRoot, vendor);
        NativePayloadIdentity payload = DescribeNativePayload(nativeRoot, vendor);
        return new()
        {
            SourceLockPath = sourceLockPath,
            SourceLockLength = new FileInfo(sourceLockPath).Length,
            SourceLockSha256 = HashFile(sourceLockPath),
            VendorManifestPath = vendorManifestPath,
            VendorManifestLength = new FileInfo(vendorManifestPath).Length,
            VendorManifestSha256 = HashFile(vendorManifestPath),
            PackageId = package.Id,
            PackageVersion = package.Version,
            PackagePath = packagePath,
            PackageLength = new FileInfo(packagePath).Length,
            PackageSha256 = HashFile(packagePath),
            RidPayloadLength = payload.Length,
            RidPayloadSha256 = payload.Sha256,
        };
    }

    private static YoloVideoRuntimeEvidence LoadRuntimeEvidence(VendorProfile vendor)
    {
        bool dynamicCode = RuntimeFeature.IsDynamicCodeSupported;
        string? ilcVersion = Environment.GetEnvironmentVariable(
            "MAOMI_YOLO_VIDEO_ILC_VERSION");
        string? instructionSet = Environment.GetEnvironmentVariable(
            "MAOMI_YOLO_VIDEO_INSTRUCTION_SET");
        if (!dynamicCode && string.IsNullOrWhiteSpace(ilcVersion))
        {
            throw new InvalidOperationException(
                "MAOMI_YOLO_VIDEO_ILC_VERSION is required for a Native AOT benchmark run.");
        }
        if (!dynamicCode && string.IsNullOrWhiteSpace(instructionSet))
        {
            throw new InvalidOperationException(
                "MAOMI_YOLO_VIDEO_INSTRUCTION_SET is required for a Native AOT benchmark run.");
        }
        ilcVersion = dynamicCode ? "not-applicable-managed-jit" : ilcVersion!.Trim();
        instructionSet = dynamicCode
            ? "not-applicable-managed-jit"
            : instructionSet!.Trim();
        return new()
        {
            Framework = RuntimeInformation.FrameworkDescription,
            OperatingSystem = RuntimeInformation.OSDescription,
            Architecture = RuntimeInformation.ProcessArchitecture.ToString(),
            Rid = vendor.RuntimeIdentifier,
            SdkVersion = ResolveSdkVersion(),
            IlcVersion = ilcVersion,
            InstructionSet = instructionSet,
            Avx2Supported = Avx2.IsSupported,
            FmaSupported = Fma.IsSupported,
            VectorFloatCount = Vector<float>.Count,
            Cpu = ResolveCpu(),
            LogicalProcessors = Environment.ProcessorCount,
            DynamicCodeSupported = dynamicCode,
            ServerGc = GCSettings.IsServerGC,
            GcConfiguration = $"Server={GCSettings.IsServerGC};" +
                $"Latency={GCSettings.LatencyMode};Concurrent",
        };
    }

    private static string ResolveSdkVersion()
    {
        string? configured = Environment.GetEnvironmentVariable("MAOMI_YOLO_VIDEO_SDK_VERSION");
        if (!string.IsNullOrWhiteSpace(configured))
            return configured.Trim();

        var start = new ProcessStartInfo("dotnet")
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        start.ArgumentList.Add("--version");
        using Process process = Process.Start(start) ??
            throw new InvalidOperationException("Unable to start dotnet for SDK evidence.");
        string output = process.StandardOutput.ReadToEnd().Trim();
        string error = process.StandardError.ReadToEnd().Trim();
        process.WaitForExit();
        if (process.ExitCode != 0 || output.Length == 0)
            throw new InvalidOperationException("dotnet --version did not report an SDK: " + error);
        return output;
    }

    private static string ResolveCpu()
    {
        string? configured = Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER");
        if (!string.IsNullOrWhiteSpace(configured))
            return configured.Trim();

        if (OperatingSystem.IsWindows())
        {
            try
            {
                using RegistryKey? key = Registry.LocalMachine.OpenSubKey(
                    @"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
                if (key?.GetValue("ProcessorNameString") is string name &&
                    !string.IsNullOrWhiteSpace(name))
                {
                    return name.Trim();
                }
            }
            catch (Exception)
            {
            }
        }

        if (OperatingSystem.IsLinux() && File.Exists("/proc/cpuinfo"))
        {
            string? modelName = File.ReadLines("/proc/cpuinfo")
                .FirstOrDefault(line => line.StartsWith("model name", StringComparison.Ordinal));
            if (modelName is not null)
            {
                int separator = modelName.IndexOf(':');
                if (separator >= 0 && separator + 1 < modelName.Length)
                    return modelName[(separator + 1)..].Trim();
            }
        }

        return RuntimeInformation.ProcessArchitecture.ToString();
    }

    private static string ResolvePackagePath()
    {
        string? configured = Environment.GetEnvironmentVariable(
            "MAOMI_YOLO_VIDEO_PACKAGE_PATH");
        if (!string.IsNullOrWhiteSpace(configured))
        {
            string path = Path.GetFullPath(configured);
            if (Directory.Exists(path))
                path = Path.Combine(path, PackageFileName);
            Require(File.Exists(path), "The configured frozen FFmpeg package exists.");
            return path;
        }

        var roots = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        AddRootAndSiblings(roots, Directory.GetCurrentDirectory());
        AddRootAndSiblings(roots, AppContext.BaseDirectory);
        foreach (string root in roots)
        {
            string[] candidates =
            [
                Path.Combine(root, "artifacts", "final-vendor-review", PackageFileName),
                Path.Combine(root, "artifacts", "vendor-abi-safeguards", "package", PackageFileName),
                Path.Combine(root, "artifacts", "yolo-video", PackageFileName),
            ];
            string? found = candidates.FirstOrDefault(File.Exists);
            if (found is not null)
                return Path.GetFullPath(found);
        }
        throw new InvalidOperationException(
            "The frozen FFmpeg package was not found. Set MAOMI_YOLO_VIDEO_PACKAGE_PATH.");
    }

    private static void AddRootAndSiblings(HashSet<string> roots, string start)
    {
        DirectoryInfo? directory = new(Path.GetFullPath(start));
        while (directory is not null)
        {
            roots.Add(directory.FullName);
            roots.Add(Path.Combine(directory.FullName, "maomi_llm"));
            directory = directory.Parent;
        }
    }

    private static PackageIdentity ReadPackageIdentity(
        string packagePath,
        string vendorManifestPath,
        string nativeRoot,
        VendorProfile vendor)
    {
        using ZipArchive archive = ZipFile.OpenRead(packagePath);
        ZipArchiveEntry? nuspec = archive.Entries.SingleOrDefault(item =>
            item.FullName.EndsWith(".nuspec", StringComparison.OrdinalIgnoreCase));
        Require(nuspec is not null, "The frozen package contains one nuspec.");
        using Stream nuspecStream = nuspec!.Open();
        using XmlReader reader = XmlReader.Create(nuspecStream);
        string id = "";
        string version = "";
        while (reader.Read())
        {
            if (!reader.IsStartElement())
                continue;
            if (reader.LocalName == "id")
                id = reader.ReadElementContentAsString();
            else if (reader.LocalName == "version")
                version = reader.ReadElementContentAsString();
            if (id.Length != 0 && version.Length != 0)
                break;
        }
        Require(id == "Maomi.LLM.Runtime.Vision.Video.FFmpeg" && version == "0.1.5",
            "The frozen package identity is exact.");

        foreach (string file in vendor.NativeFiles)
        {
            string outputPath = Path.Combine(nativeRoot, file);
            ZipArchiveEntry? packageFile = archive.GetEntry(
                $"runtimes/{vendor.RuntimeIdentifier}/native/" + file);
            Require(packageFile is not null, "The package contains " + file + ".");
            using Stream output = File.OpenRead(outputPath);
            using Stream packaged = packageFile!.Open();
            Require(SHA256.HashData(output).AsSpan().SequenceEqual(
                    SHA256.HashData(packaged)),
                "The package and executed RID payload match for " + file + ".");
        }
        Require(HashFile(vendorManifestPath).Equals(
            vendor.ManifestSha256,
            StringComparison.Ordinal),
            "The executed vendor manifest is the approved payload.");
        ZipArchiveEntry? packagedManifest = archive.GetEntry(
            $"runtimes/{vendor.RuntimeIdentifier}/native/FFMPEG-VENDOR-MANIFEST.json");
        Require(packagedManifest is not null,
            "The package contains the vendor manifest for the current RID.");
        using Stream outputManifest = File.OpenRead(vendorManifestPath);
        using Stream packageManifest = packagedManifest!.Open();
        Require(SHA256.HashData(outputManifest).AsSpan().SequenceEqual(
                SHA256.HashData(packageManifest)),
            "The package and executed RID manifest match.");
        return new(id, version);
    }

    private static NativePayloadIdentity DescribeNativePayload(
        string nativeRoot,
        VendorProfile vendor)
    {
        var inventory = new StringBuilder();
        long length = 0;
        foreach (string file in vendor.NativeFiles
                     .Order(StringComparer.Ordinal))
        {
            string path = Path.Combine(nativeRoot, file);
            FileInfo info = new(path);
            length = checked(length + info.Length);
            inventory.Append(file).Append(':').Append(info.Length)
                .Append(':').Append(HashFile(path)).Append('\n');
        }
        return new(length, Convert.ToHexStringLower(
            SHA256.HashData(Encoding.UTF8.GetBytes(inventory.ToString()))));
    }

    private static string HashFile(string path) =>
        Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path)));

    private static long[] Concat(IEnumerable<long[]> arrays)
    {
        long[][] values = arrays.ToArray();
        long[] result = new long[values.Sum(item => item.Length)];
        int offset = 0;
        foreach (long[] array in values)
        {
            Array.Copy(array, 0, result, offset, array.Length);
            offset += array.Length;
        }
        return result;
    }

    private sealed record PackageIdentity(string Id, string Version);
    private sealed record NativePayloadIdentity(long Length, string Sha256);

    private sealed record VendorProfile(
        string RuntimeIdentifier,
        string SourceLockFileName,
        string SourceLockSha256,
        string ManifestSha256,
        string[] NativeFiles)
    {
        internal static VendorProfile ForHost()
        {
            if (RuntimeInformation.OSArchitecture != Architecture.X64)
                throw new PlatformNotSupportedException("The benchmark requires an x64 host.");

            if (OperatingSystem.IsWindows())
            {
                return new(
                    "win-x64",
                    "ffmpeg-vendor.lock.json",
                    "227d346553ed03cb7a86aa97f119cd695192bc99c374eb6f8e02e41807e7325b",
                    "9b43300c24a9f3a528d5cbd7b083e72bf859920625937ec254499980350a19de",
                    [
                        "avcodec-61.dll", "avformat-61.dll", "avutil-59.dll",
                        "swresample-5.dll", "swscale-8.dll",
                    ]);
            }

            if (OperatingSystem.IsLinux())
            {
                return new(
                    "linux-x64",
                    "ffmpeg-vendor-linux-x64.lock.json",
                    "de2f0233485b5888ac38faff756aa45b6f8bbd527aee642824571df305efacb7",
                    "59e7406112a543f2ea49ad4dcec09762dc795dd52cf6eedf464f15c6b7effedb",
                    [
                        "libavcodec.so.61", "libavformat.so.61", "libavutil.so.59",
                        "libswresample.so.5", "libswscale.so.8",
                    ]);
            }

            throw new PlatformNotSupportedException(
                "The benchmark requires win-x64 or linux-x64.");
        }
    }
}

internal sealed class YoloVideoBenchmarkFixture
{
    private YoloVideoBenchmarkFixture(
        string codec,
        string manifestPath,
        string mediaPath,
        long mediaLength,
        string mediaSha256,
        long manifestLength,
        string manifestSha256,
        YoloVideoGeometry geometry,
        int maximumWidth,
        int maximumHeight,
        long maximumFrameBytes,
        int decoderThreads,
        YoloVideoExpectedFrame[] frames)
    {
        Codec = codec;
        ManifestPath = manifestPath;
        MediaPath = mediaPath;
        MediaLength = mediaLength;
        MediaSha256 = mediaSha256;
        ManifestLength = manifestLength;
        ManifestSha256 = manifestSha256;
        Geometry = geometry;
        MaximumWidth = maximumWidth;
        MaximumHeight = maximumHeight;
        MaximumFrameBytes = maximumFrameBytes;
        DecoderThreads = decoderThreads;
        Frames = frames;
    }

    internal string Codec { get; }
    internal string ManifestPath { get; }
    internal string MediaPath { get; }
    internal long MediaLength { get; }
    internal string MediaSha256 { get; }
    internal long ManifestLength { get; }
    internal string ManifestSha256 { get; }
    internal YoloVideoGeometry Geometry { get; }
    internal int MaximumWidth { get; }
    internal int MaximumHeight { get; }
    internal long MaximumFrameBytes { get; }
    internal int DecoderThreads { get; }
    internal YoloVideoExpectedFrame[] Frames { get; }

    internal static YoloVideoBenchmarkFixture Load(
        string fixtureRoot,
        string name,
        YoloVideoModelEvidence model,
        bool requireFixtureModelBinding)
    {
        string manifestPath = Path.Combine(fixtureRoot, name + ".manifest.json");
        byte[] bytes = Canonicalize(File.ReadAllBytes(manifestPath));
        string manifestHash = Convert.ToHexStringLower(SHA256.HashData(bytes));
        string sidecar = File.ReadAllText(manifestPath + ".sha256").TrimEnd('\r', '\n');
        YoloVideoBenchmarkSupport.Require(sidecar == manifestHash,
            "The fixture manifest sidecar matches " + name + ".");
        using JsonDocument document = JsonDocument.Parse(bytes);
        JsonElement root = document.RootElement;
        YoloVideoBenchmarkSupport.Require(root.GetProperty("schemaVersion").GetInt32() == 1 &&
            root.GetProperty("name").GetString() == name &&
            root.GetProperty("frameCount").GetInt32() == 60,
            "The primary fixture schema, name, and frame count are frozen.");

        string codecValue = root.GetProperty("codec").GetString()!;
        string codec = codecValue switch
        {
            "h264" => "H264",
            "hevc" => "H265",
            _ => throw new InvalidOperationException("Unsupported primary fixture codec."),
        };
        JsonElement source = root.GetProperty("source");
        JsonElement[] sourceHashes = source.GetProperty("frameSha256")
            .EnumerateArray().ToArray();
        YoloVideoBenchmarkSupport.Require(sourceHashes.Length == 60 &&
            source.GetProperty("bytes").GetInt64() == 373_248_000,
            "The fixture source RGB ledger is exact.");

        JsonElement media = root.GetProperty("media");
        string mediaFile = media.GetProperty("file").GetString()!;
        string mediaPath = Path.Combine(fixtureRoot, mediaFile);
        long mediaLength = new FileInfo(mediaPath).Length;
        string mediaHash = HashFile(mediaPath);
        YoloVideoBenchmarkSupport.Require(mediaLength == media.GetProperty("bytes").GetInt64() &&
            mediaHash.Equals(media.GetProperty("sha256").GetString(),
                StringComparison.OrdinalIgnoreCase),
            "The fixture media length and hash are frozen.");

        JsonElement geometry = root.GetProperty("geometry");
        var decodedGeometry = new YoloVideoGeometry(
            geometry.GetProperty("encodedWidth").GetInt32(),
            geometry.GetProperty("encodedHeight").GetInt32(),
            geometry.GetProperty("displayWidth").GetInt32(),
            geometry.GetProperty("displayHeight").GetInt32(),
            geometry.GetProperty("decodedWidth").GetInt32(),
            geometry.GetProperty("decodedHeight").GetInt32(),
            geometry.GetProperty("strideBytes").GetInt32(),
            geometry.GetProperty("rotationDegrees").GetInt32(),
            geometry.GetProperty("sampleAspectRatioNumerator").GetInt32(),
            geometry.GetProperty("sampleAspectRatioDenominator").GetInt32());
        YoloVideoBenchmarkSupport.Require(decodedGeometry.PixelExtentBytes == 6_220_800,
            "The 1080p fixture pixel extent is exact.");

        JsonElement modelJson = root.GetProperty("model");
        if (requireFixtureModelBinding)
        {
            YoloVideoBenchmarkSupport.Require(
                modelJson.GetProperty("bytes").GetInt64() == model.Length &&
                model.Sha256.Equals(modelJson.GetProperty("sha256").GetString(),
                    StringComparison.OrdinalIgnoreCase),
                "The fixture binds the exact model length and SHA-256.");
        }

        JsonElement options = root.GetProperty("options");
        YoloVideoExpectedFrame[] frames = root.GetProperty("frames").EnumerateArray()
            .Select(ParseFrame).ToArray();
        YoloVideoBenchmarkSupport.Require(frames.Length == 60,
            "The fixture contains exactly 60 expected frames.");
        for (int index = 0; index < frames.Length; index++)
        {
            YoloVideoBenchmarkSupport.Require(frames[index].Number == index &&
                frames[index].RgbLength == decodedGeometry.PixelExtentBytes,
                "The expected frame ordinal and RGB length are exact.");
        }
        return new(
            codec,
            manifestPath,
            mediaPath,
            mediaLength,
            mediaHash,
            bytes.Length,
            manifestHash,
            decodedGeometry,
            options.GetProperty("maximumWidth").GetInt32(),
            options.GetProperty("maximumHeight").GetInt32(),
            options.GetProperty("maximumFrameBytes").GetInt64(),
            options.GetProperty("decoderThreads").GetInt32(),
            frames);
    }

    internal void VerifySourceInfo(YoloVideoSourceInfo info)
    {
        YoloVideoBenchmarkSupport.Require(info.Geometry == Geometry &&
            info.MaximumFrameBytes == MaximumFrameBytes,
            "The source geometry and owned frame limit match " + Codec + ".");
    }

    internal void VerifyFrame(YoloVideoFrame frame, int number)
    {
        YoloVideoExpectedFrame expected = Frames[number];
        YoloVideoBenchmarkSupport.Require(frame.Info.SequenceNumber == number + 1 &&
            frame.Info.ConnectionEpoch == 0 &&
            frame.Info.Geometry == Geometry &&
            frame.Length == expected.RgbLength &&
            frame.Pixels.Length == expected.RgbLength &&
            Convert.ToHexStringLower(SHA256.HashData(frame.Pixels.Span)) == expected.RgbSha256 &&
            frame.Info.PresentationTimestamp?.RawValue == expected.Pts &&
            frame.Info.PresentationTimestamp?.EpochValue == expected.EpochPts,
            $"{Codec} decoded frame {number} bytes, hash, geometry, and PTS match the fixture.");
    }

    private static YoloVideoExpectedFrame ParseFrame(JsonElement frame)
    {
        var boxes = new List<YoloVideoExpectedBox>();
        foreach (JsonElement box in frame.GetProperty("boxes").EnumerateArray())
        {
            boxes.Add(new(
                box.GetProperty("x").GetSingle(),
                box.GetProperty("y").GetSingle(),
                box.GetProperty("width").GetSingle(),
                box.GetProperty("height").GetSingle(),
                box.GetProperty("classId").GetInt32(),
                box.GetProperty("className").GetString()!,
                box.GetProperty("confidence").GetSingle(),
                box.GetProperty("xTolerance").GetSingle(),
                box.GetProperty("yTolerance").GetSingle(),
                box.GetProperty("widthTolerance").GetSingle(),
                box.GetProperty("heightTolerance").GetSingle(),
                box.GetProperty("confidenceTolerance").GetSingle()));
        }
        return new(
            frame.GetProperty("number").GetInt32(),
            NullableInt64(frame, "pts"),
            NullableInt64(frame, "epochPts"),
            frame.GetProperty("rgbLength").GetInt32(),
            frame.GetProperty("rgbSha256").GetString()!,
            boxes.ToArray());
    }

    private static long? NullableInt64(JsonElement parent, string name)
    {
        JsonElement value = parent.GetProperty(name);
        return value.ValueKind == JsonValueKind.Null ? null : value.GetInt64();
    }

    private static byte[] Canonicalize(byte[] bytes)
    {
        bool sawCrLf = false;
        bool sawLf = false;
        for (int index = 0; index < bytes.Length; index++)
        {
            if (bytes[index] == '\r')
            {
                YoloVideoBenchmarkSupport.Require(index + 1 < bytes.Length &&
                    bytes[index + 1] == '\n', "The fixture manifest has no bare CR line ending.");
                sawCrLf = true;
                index++;
            }
            else if (bytes[index] == '\n')
            {
                sawLf = true;
            }
        }
        YoloVideoBenchmarkSupport.Require(!(sawLf && sawCrLf),
            "The fixture manifest line endings are not mixed.");
        if (!sawCrLf)
            return bytes;
        byte[] canonical = new byte[bytes.Length - bytes.Count(item => item == '\r')];
        int offset = 0;
        foreach (byte value in bytes)
        {
            if (value != '\r')
                canonical[offset++] = value;
        }
        return canonical;
    }

    private static string HashFile(string path) =>
        Convert.ToHexStringLower(SHA256.HashData(File.ReadAllBytes(path)));
}

internal sealed record YoloVideoExpectedFrame(
    int Number,
    long? Pts,
    long? EpochPts,
    int RgbLength,
    string RgbSha256,
    YoloVideoExpectedBox[] Boxes);

internal sealed record YoloVideoExpectedBox(
    float X,
    float Y,
    float Width,
    float Height,
    int ClassId,
    string ClassName,
    float Confidence,
    float XTolerance,
    float YTolerance,
    float WidthTolerance,
    float HeightTolerance,
    float ConfidenceTolerance);

internal sealed record YoloVideoDirectFrame(
    byte[] Pixels,
    int Width,
    int Height,
    int StrideBytes,
    YoloBox[] Boxes);
