using System.Diagnostics;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static unsafe partial class FfmpegNativeLibrary
{
    private const string RequiredRid = "win-x64";
    private const string ManifestFileName = "FFMPEG-VENDOR-MANIFEST.json";
    private const uint LoadLibrarySearchDllLoadDir = 0x00000100;
    private const uint LoadLibrarySearchSystem32 = 0x00000800;
    private const string ExpectedManifestSha256 =
        "9B43300C24A9F3A528D5CBD7B083E72BF859920625937EC254499980350A19DE";

    private static readonly object Sync = new();
    private static readonly Dictionary<string, nint> ActiveHandles =
        new(StringComparer.Ordinal);
    private static readonly List<RetainedModule> RetainedModules = [];
    private static readonly NativeProfile[] Profiles = CreateProfiles();
    private static readonly string[] LegalPaths =
    [
        "notices/FFMPEG-COPYRIGHT.txt",
        "notices/FFMPEG-SOURCE-OFFER.md",
        "notices/LGPL-3.0-or-later.txt",
        "notices/GPL-3.0-or-later.txt",
    ];
    private static readonly string[] SystemImports =
    [
        "ADVAPI32.dll", "bcrypt.dll", "CRYPT32.dll", "GDI32.dll",
        "IPHLPAPI.DLL", "KERNEL32.dll", "d2d1.dll", "DWrite.dll",
        "CFGMGR32.dll", "Secur32.dll", "SHELL32.dll", "USER32.dll",
        "WS2_32.dll", "ntdll.dll", "ole32.dll",
        "api-ms-win-core-synch-l1-2-0.dll",
        "api-ms-win-crt-convert-l1-1-0.dll",
        "api-ms-win-crt-environment-l1-1-0.dll",
        "api-ms-win-crt-filesystem-l1-1-0.dll",
        "api-ms-win-crt-heap-l1-1-0.dll",
        "api-ms-win-crt-locale-l1-1-0.dll",
        "api-ms-win-crt-math-l1-1-0.dll",
        "api-ms-win-crt-private-l1-1-0.dll",
        "api-ms-win-crt-runtime-l1-1-0.dll",
        "api-ms-win-crt-stdio-l1-1-0.dll",
        "api-ms-win-crt-string-l1-1-0.dll",
        "api-ms-win-crt-time-l1-1-0.dll",
        "api-ms-win-crt-utility-l1-1-0.dll",
    ];
    private static readonly string[] LoadOrder =
    [
        "avutil-59.dll",
        "swresample-5.dll",
        "swscale-8.dll",
        "avcodec-61.dll",
        "avformat-61.dll",
    ];

    private static IReadOnlyList<string> loadedPaths = Array.Empty<string>();
    private static string? loadedRoot;
    private static bool resolverInstalled;
    private static bool networkInitialized;
    private static bool shutdown;
    private static int activeLifetimeCount;
    private static int networkInitializationCount;
    private static int networkDeinitializationCount;
    private static Action<IReadOnlyDictionary<string, string>>? preLoadTestHook;
    private static Action<string, IReadOnlyDictionary<string, string>>? moduleLoadedTestHook;
    private static Action<IReadOnlyDictionary<string, string>>? nativeProbesTestHook;

    internal static IReadOnlyList<string> LoadedPaths
    {
        get
        {
            lock (Sync)
                return loadedPaths;
        }
    }

    internal static int ActiveLifetimeCount
    {
        get
        {
            lock (Sync)
                return activeLifetimeCount;
        }
    }

    internal static int RetainedModuleCount
    {
        get
        {
            lock (Sync)
                return RetainedModules.Count;
        }
    }

    internal static bool IsNetworkInitialized
    {
        get
        {
            lock (Sync)
                return networkInitialized;
        }
    }

    internal static bool IsShutdown
    {
        get
        {
            lock (Sync)
                return shutdown;
        }
    }

    internal static int NetworkInitializationCount
    {
        get
        {
            lock (Sync)
                return networkInitializationCount;
        }
    }

    internal static int NetworkDeinitializationCount
    {
        get
        {
            lock (Sync)
                return networkDeinitializationCount;
        }
    }

    internal static FfmpegNativeLifetime Initialize(string packageRoot, string rid) =>
        Initialize(packageRoot, rid, new FfmpegVideoOptions());

    internal static FfmpegNativeLifetime Initialize(
        string packageRoot,
        string rid,
        FfmpegVideoOptions options,
        FfmpegRtspOptions? rtspOptions = null)
    {
        ValidateOptions(options, rtspOptions);

        lock (Sync)
        {
            if (shutdown)
                throw FfmpegErrors.AbiMismatch();

            if (loadedRoot is not null)
            {
                try
                {
                    Require(rid == RequiredRid, "rid");
                    Require(OperatingSystem.IsWindows() &&
                        RuntimeInformation.OSArchitecture == Architecture.X64, "host");
                    PackageLocation location = LocatePackage(packageRoot);
                    Require(StringEquals(loadedRoot, location.RidRoot), "root");
                    activeLifetimeCount++;
                    return FfmpegNativeLifetime.Create();
                }
                catch
                {
                    throw FfmpegErrors.AbiMismatch();
                }
            }

            bool exactModuleLoaded = false;
            try
            {
                Require(rid == RequiredRid, "rid");
                Require(OperatingSystem.IsWindows() &&
                    RuntimeInformation.OSArchitecture == Architecture.X64, "host");
                PackageLocation location = LocatePackage(packageRoot);
                var fileLocks = new List<FileStream>(Profiles.Length);
                try
                {
                    QualifiedPackage package = QualifyPackage(location, fileLocks);
                    RequireAdmittedModulesAtRoot(package.RidRoot);
                    var loadedModulePaths = new Dictionary<string, string>(
                        StringComparer.Ordinal);
                    foreach (string fileName in LoadOrder)
                    {
                        string path = package.Paths[fileName];
                        nint handle = LoadLibraryEx(
                            path, 0, LoadLibrarySearchDllLoadDir | LoadLibrarySearchSystem32);
                        Require(handle != 0, "load");
                        exactModuleLoaded = true;
                        RetainedModules.Add(new RetainedModule(handle, path));
                        ActiveHandles[fileName] = handle;
                        ActiveHandles[Path.GetFileNameWithoutExtension(fileName)] = handle;
                        string actualPath = GetLoadedModulePath(handle);
                        Require(IsContainedBy(actualPath, package.RidRoot) &&
                            StringEquals(actualPath, path), "loaded path");
                        moduleLoadedTestHook?.Invoke(fileName, package.Paths);
                        RequireAdmittedModulesAtRoot(package.RidRoot);
                        loadedModulePaths.Add(fileName, actualPath);
                    }

                    InstallResolver();
                    ProbeNativeIdentity(package);
                    nativeProbesTestHook?.Invoke(package.Paths);
                    RequireAdmittedModulesAtRoot(package.RidRoot);
                    networkInitializationCount++;
                    Require(AvFormatNative.NetworkInit() == 0, "network initialization");
                    networkInitialized = true;
                    nativeProbesTestHook?.Invoke(package.Paths);
                    RequireAdmittedModulesAtRoot(package.RidRoot);

                    loadedPaths = Array.AsReadOnly(Profiles
                        .Select(profile => loadedModulePaths[profile.FileName])
                        .OrderBy(Path.GetFileName, StringComparer.Ordinal)
                        .ToArray());
                    loadedRoot = package.RidRoot;
                    activeLifetimeCount = 1;
                    return FfmpegNativeLifetime.Create();
                }
                finally
                {
                    DisposeLocks(fileLocks);
                }
            }
            catch
            {
                if (exactModuleLoaded || RetainedModules.Count != 0)
                    ShutdownCore();
                throw FfmpegErrors.AbiMismatch();
            }
        }
    }

    internal static void ReleaseLifetime()
    {
        lock (Sync)
        {
            if (activeLifetimeCount == 0)
                return;

            activeLifetimeCount--;
            if (activeLifetimeCount == 0)
                ShutdownCore();
        }
    }

    internal static void Reset()
    {
        lock (Sync)
        {
            if (activeLifetimeCount != 0)
                throw FfmpegErrors.AbiMismatch();

            if (!shutdown)
                ShutdownCore();
        }
    }

    internal static void Shutdown() => Reset();

    internal static void SetPreLoadTestHook(
        Action<IReadOnlyDictionary<string, string>>? hook)
    {
        lock (Sync)
            preLoadTestHook = hook;
    }

    internal static void SetModuleLoadedTestHook(
        Action<string, IReadOnlyDictionary<string, string>>? hook)
    {
        lock (Sync)
            moduleLoadedTestHook = hook;
    }

    internal static void SetNativeProbesTestHook(
        Action<IReadOnlyDictionary<string, string>>? hook)
    {
        lock (Sync)
            nativeProbesTestHook = hook;
    }

    private static void ValidateOptions(
        FfmpegVideoOptions options,
        FfmpegRtspOptions? rtspOptions)
    {
        try
        {
            if (options is null)
                throw new ArgumentNullException(nameof(options));
            options.Validate();
            rtspOptions?.Validate();
        }
        catch (ArgumentException)
        {
            throw FfmpegErrors.InvalidArgument();
        }
    }

    private static void ShutdownCore()
    {
        shutdown = true;
        if (networkInitialized)
        {
            networkDeinitializationCount++;
            try
            {
                _ = AvFormatNative.NetworkDeinit();
            }
            catch
            {
            }
            networkInitialized = false;
        }

        loadedPaths = Array.Empty<string>();
        loadedRoot = null;
        activeLifetimeCount = 0;
    }

    internal static void ValidateManagedAbi()
    {
        try
        {
            Require(FfmpegAbiConstants.PointerSize == IntPtr.Size, "pointer");
            Require(FfmpegAbiConstants.CallingConvention == "Cdecl", "call");
            CheckLayout<AvFormatContext>(
                FfmpegAbiConstants.AvFormatContextSize,
                FfmpegAbiConstants.AvFormatContextAlignment,
                ("NbStreams", FfmpegAbiConstants.AvFormatContextNbStreamsOffset),
                ("Streams", FfmpegAbiConstants.AvFormatContextStreamsOffset),
                ("Duration", FfmpegAbiConstants.AvFormatContextDurationOffset),
                ("Flags", FfmpegAbiConstants.AvFormatContextFlagsOffset),
                ("InterruptCallback", FfmpegAbiConstants.AvFormatContextInterruptCallbackOffset));
            CheckLayout<AvStream>(
                FfmpegAbiConstants.AvStreamSize,
                FfmpegAbiConstants.AvStreamAlignment,
                ("Index", FfmpegAbiConstants.AvStreamIndexOffset),
                ("Id", FfmpegAbiConstants.AvStreamIdOffset),
                ("CodecParameters", FfmpegAbiConstants.AvStreamCodecparOffset),
                ("TimeBase", FfmpegAbiConstants.AvStreamTimeBaseOffset),
                ("StartTime", FfmpegAbiConstants.AvStreamStartTimeOffset),
                ("Duration", FfmpegAbiConstants.AvStreamDurationOffset),
                ("SampleAspectRatio", FfmpegAbiConstants.AvStreamSampleAspectRatioOffset),
                ("AverageFrameRate", FfmpegAbiConstants.AvStreamAvgFrameRateOffset),
                ("SideData", FfmpegAbiConstants.AvStreamSideDataOffset),
                ("NbSideData", FfmpegAbiConstants.AvStreamNbSideDataOffset));
            CheckLayout<AvCodecParameters>(
                FfmpegAbiConstants.AvCodecParametersSize,
                FfmpegAbiConstants.AvCodecParametersAlignment,
                ("CodecType", FfmpegAbiConstants.AvCodecParametersCodecTypeOffset),
                ("CodecId", FfmpegAbiConstants.AvCodecParametersCodecIdOffset),
                ("CodecTag", FfmpegAbiConstants.AvCodecParametersCodecTagOffset),
                ("ExtraData", FfmpegAbiConstants.AvCodecParametersExtradataOffset),
                ("ExtraDataSize", FfmpegAbiConstants.AvCodecParametersExtradataSizeOffset),
                ("CodedSideData", FfmpegAbiConstants.AvCodecParametersCodedSideDataOffset),
                ("NbCodedSideData", FfmpegAbiConstants.AvCodecParametersNbCodedSideDataOffset),
                ("Format", FfmpegAbiConstants.AvCodecParametersFormatOffset),
                ("BitRate", FfmpegAbiConstants.AvCodecParametersBitRateOffset),
                ("Width", FfmpegAbiConstants.AvCodecParametersWidthOffset),
                ("Height", FfmpegAbiConstants.AvCodecParametersHeightOffset),
                ("SampleAspectRatio", FfmpegAbiConstants.AvCodecParametersSampleAspectRatioOffset),
                ("FrameRate", FfmpegAbiConstants.AvCodecParametersFramerateOffset));
            CheckLayout<AvPacket>(
                FfmpegAbiConstants.AvPacketSize,
                FfmpegAbiConstants.AvPacketAlignment,
                ("Pts", FfmpegAbiConstants.AvPacketPtsOffset),
                ("Dts", FfmpegAbiConstants.AvPacketDtsOffset),
                ("Data", FfmpegAbiConstants.AvPacketDataOffset),
                ("Size", FfmpegAbiConstants.AvPacketSizeOffset),
                ("StreamIndex", FfmpegAbiConstants.AvPacketStreamIndexOffset),
                ("Flags", FfmpegAbiConstants.AvPacketFlagsOffset),
                ("SideData", FfmpegAbiConstants.AvPacketSideDataOffset),
                ("SideDataElements", FfmpegAbiConstants.AvPacketSideDataElemsOffset),
                ("Duration", FfmpegAbiConstants.AvPacketDurationOffset),
                ("TimeBase", FfmpegAbiConstants.AvPacketTimeBaseOffset));
            CheckLayout<AvPacketSideData>(
                FfmpegAbiConstants.AvPacketSideDataSize,
                FfmpegAbiConstants.AvPacketSideDataAlignment,
                ("Data", FfmpegAbiConstants.AvPacketSideDataDataOffset),
                ("Size", FfmpegAbiConstants.AvPacketSideDataSizeOffset),
                ("Type", FfmpegAbiConstants.AvPacketSideDataTypeOffset));
            CheckLayout<AvFrame>(
                FfmpegAbiConstants.AvFrameSize,
                FfmpegAbiConstants.AvFrameAlignment,
                ("Data", FfmpegAbiConstants.AvFrameDataOffset),
                ("LineSize", FfmpegAbiConstants.AvFrameLinesizeOffset),
                ("ExtendedData", FfmpegAbiConstants.AvFrameExtendedDataOffset),
                ("Width", FfmpegAbiConstants.AvFrameWidthOffset),
                ("Height", FfmpegAbiConstants.AvFrameHeightOffset),
                ("Format", FfmpegAbiConstants.AvFrameFormatOffset),
                ("SampleAspectRatio", FfmpegAbiConstants.AvFrameSampleAspectRatioOffset),
                ("Pts", FfmpegAbiConstants.AvFramePtsOffset),
                ("Flags", FfmpegAbiConstants.AvFrameFlagsOffset),
                ("BestEffortTimestamp", FfmpegAbiConstants.AvFrameBestEffortTimestampOffset),
                ("Duration", FfmpegAbiConstants.AvFrameDurationOffset));
            CheckLayout<AvCodecContext>(
                FfmpegAbiConstants.AvCodecContextSize,
                FfmpegAbiConstants.AvCodecContextAlignment,
                ("TimeBase", FfmpegAbiConstants.AvCodecContextTimeBaseOffset),
                ("SampleAspectRatio", FfmpegAbiConstants.AvCodecContextSampleAspectRatioOffset),
                ("ThreadCount", FfmpegAbiConstants.AvCodecContextThreadCountOffset));
            CheckLayout<AvRational>(
                FfmpegAbiConstants.AvRationalSize,
                FfmpegAbiConstants.AvRationalAlignment,
                ("Num", FfmpegAbiConstants.AvRationalNumOffset),
                ("Den", FfmpegAbiConstants.AvRationalDenOffset));
            CheckLayout<AvioInterruptCallback>(
                FfmpegAbiConstants.AvioInterruptCallbackSize,
                FfmpegAbiConstants.AvioInterruptCallbackAlignment,
                ("Callback", FfmpegAbiConstants.AvioInterruptCallbackCallbackOffset),
                ("Opaque", FfmpegAbiConstants.AvioInterruptCallbackOpaqueOffset));
        }
        catch
        {
            throw FfmpegErrors.AbiMismatch();
        }
    }

    private static PackageLocation LocatePackage(string packageRoot)
    {
        Require(!string.IsNullOrWhiteSpace(packageRoot), "root");
        string fullPackageRoot = Path.TrimEndingDirectorySeparator(Path.GetFullPath(packageRoot));
        string ridRoot = Path.GetFullPath(Path.Combine(
            fullPackageRoot, "runtimes", RequiredRid, "native"));
        Require(IsContainedBy(ridRoot, fullPackageRoot), "root");
        return new PackageLocation(fullPackageRoot, ridRoot);
    }

    private static QualifiedPackage QualifyPackage(
        PackageLocation location,
        ICollection<FileStream> openedLocks)
    {
        RejectReparse(location.PackageRoot);
        RejectReparse(Path.Combine(location.PackageRoot, "runtimes"));
        RejectReparse(Path.Combine(location.PackageRoot, "runtimes", RequiredRid));
        RejectReparse(location.RidRoot);
        string ridRoot = location.RidRoot;
        Require(Directory.Exists(ridRoot), "root");

        ValidateManagedAbi();
        Dictionary<string, string> paths = ValidateExactRidContents(ridRoot);
        Dictionary<string, FileStream> moduleLocks = OpenModuleLocks(paths, openedLocks);
        preLoadTestHook?.Invoke(paths);
        byte[] manifestBytes = File.ReadAllBytes(paths[ManifestFileName]);
        Require(Sha256(manifestBytes) == ExpectedManifestSha256, "manifest hash");
        ManifestContract manifest = ValidateManifest(manifestBytes, moduleLocks);
        ValidatePeGraph(moduleLocks);
        return new QualifiedPackage(ridRoot, paths, manifest);
    }

    private static Dictionary<string, FileStream> OpenModuleLocks(
        IReadOnlyDictionary<string, string> paths,
        ICollection<FileStream> openedLocks)
    {
        var locks = new Dictionary<string, FileStream>(StringComparer.Ordinal);
        foreach (string fileName in LoadOrder)
        {
            var stream = new FileStream(
                paths[fileName], FileMode.Open, FileAccess.Read, FileShare.Read);
            openedLocks.Add(stream);
            locks.Add(fileName, stream);
        }

        return locks;
    }

    private static Dictionary<string, string> ValidateExactRidContents(string ridRoot)
    {
        string[] expected = Profiles.Select(profile => profile.FileName)
            .Append(ManifestFileName)
            .Order(StringComparer.Ordinal)
            .ToArray();
        string[] actual = Directory.EnumerateFileSystemEntries(ridRoot, "*", SearchOption.TopDirectoryOnly)
            .Select(Path.GetFileName)
            .Select(name => name ?? string.Empty)
            .Order(StringComparer.Ordinal)
            .ToArray();
        Require(actual.SequenceEqual(expected, StringComparer.Ordinal), "entries");

        var paths = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string fileName in expected)
        {
            string path = Path.GetFullPath(Path.Combine(ridRoot, fileName));
            Require(IsContainedBy(path, ridRoot), "path");
            Require(File.Exists(path), "entry");
            RejectReparse(path);
            paths.Add(fileName, path);
        }
        return paths;
    }

    private static ManifestContract ValidateManifest(
        ReadOnlyMemory<byte> manifestBytes,
        IReadOnlyDictionary<string, FileStream> moduleLocks)
    {
        using JsonDocument document = JsonDocument.Parse(manifestBytes, new JsonDocumentOptions
        {
            AllowTrailingCommas = false,
            CommentHandling = JsonCommentHandling.Disallow,
            MaxDepth = 16,
        });
        JsonElement root = document.RootElement;
        RequireInt(root, "schemaVersion", 4);
        RequireString(root, "profile", "maomi-ffmpeg-win-x64-lgpl-v4");
        RequireString(root, "packageId", "Maomi.LLM.Runtime.Vision.Video.FFmpeg");
        RequireString(root, "architecture", RequiredRid);
        RequireString(root, "ffmpegVersion", FfmpegAbiConstants.FfmpegVersion);
        RequireString(root, "buildIdentity", FfmpegAbiConstants.BuildIdentity);
        RequireString(root, "sourceRevision", FfmpegAbiConstants.SourceRevision);
        RequireString(root, "spdxLicense", "LGPL-3.0-or-later");
        RequireString(root, "configurationSha256",
            "59B7885BC436F304CF5DD14D0E67BEDCFECF6153E95566817E3659C9BBD22344");
        string configuration = RequireString(root, "configuration");
        Require(Sha256(Encoding.ASCII.GetBytes(configuration)) ==
            "59B7885BC436F304CF5DD14D0E67BEDCFECF6153E95566817E3659C9BBD22344", "config hash");
        Require(configuration.Contains("--enable-version3", StringComparison.Ordinal) &&
            configuration.Contains("--enable-shared", StringComparison.Ordinal) &&
            configuration.Contains("--disable-static", StringComparison.Ordinal) &&
            configuration.Contains("--enable-pthreads", StringComparison.Ordinal) &&
            configuration.Contains("--enable-libaom", StringComparison.Ordinal) &&
            configuration.Contains("--enable-libopenh264", StringComparison.Ordinal) &&
            !configuration.Contains("--enable-gpl", StringComparison.Ordinal) &&
            !configuration.Contains("--enable-static", StringComparison.Ordinal), "config profile");

        JsonElement files = root.GetProperty("files");
        Require(files.ValueKind == JsonValueKind.Array &&
            files.GetArrayLength() == Profiles.Length, "files");
        for (int index = 0; index < Profiles.Length; index++)
        {
            NativeProfile profile = Profiles[index];
            JsonElement file = files[index];
            RequireString(file, "path", profile.FileName);
            RequireLong(file, "length", profile.Length);
            string hash = RequireString(file, "sha256");
            RequireString(file, "sha256", profile.Sha256);
            byte[] bytes = ReadAllBytes(moduleLocks[profile.FileName]);
            Require(bytes.LongLength == profile.Length, "length");
            Require(Sha256(bytes) == profile.Sha256 && hash == profile.Sha256, "file hash");
        }

        JsonElement libraries = root.GetProperty("libraries");
        Require(libraries.ValueKind == JsonValueKind.Array &&
            libraries.GetArrayLength() == Profiles.Length, "libraries");
        for (int index = 0; index < Profiles.Length; index++)
        {
            NativeProfile profile = Profiles[index];
            JsonElement library = libraries[index];
            RequireString(library, "fileName", profile.FileName);
            RequireInt(library, "abiMajor", profile.AbiMajor);
            RequireInt(library, "packedVersion", profile.PackedVersion);
            RequireStringArray(library.GetProperty("vendoredDependencies"), profile.Dependencies);
        }

        RequireStringArray(root.GetProperty("legalPaths"), LegalPaths);
        return new ManifestContract(configuration);
    }

    private static void ValidatePeGraph(IReadOnlyDictionary<string, FileStream> moduleLocks)
    {
        var images = new Dictionary<string, PeImage>(StringComparer.Ordinal);
        foreach (NativeProfile profile in Profiles)
        {
            PeImage image = ParsePe(moduleLocks[profile.FileName]);
            Require(image.Machine == 34404 && image.OptionalMagic == 523 &&
                image.ImageBase == 6442450944 && image.Subsystem == 3 &&
                image.Characteristics == 8750 && image.DllCharacteristics == 352 &&
                image.Timestamp == 1743424474 && image.ExportCount == profile.ExportCount,
                "pe identity");
            Require(image.SecurityDirectoryLength == 0 && image.DebugDirectoryLength == 0 &&
                image.DelayImportDirectoryLength == 0, "pe directories");
            Require(profile.RequiredExports.All(image.Exports.Contains), "exports");
            Require(!profile.ForbiddenExports.Any(image.Exports.Contains), "forbidden exports");

            string[] vendored = image.Imports
                .Where(import => Profiles.Any(candidate =>
                    StringEquals(candidate.FileName, import)))
                .ToArray();
            Require(vendored.SequenceEqual(profile.Dependencies, StringComparer.OrdinalIgnoreCase),
                "vendored graph");
            Require(image.Imports.All(import =>
                    Profiles.Any(candidate => StringEquals(candidate.FileName, import)) ||
                    SystemImports.Contains(import, StringComparer.OrdinalIgnoreCase)),
                "system graph");
            foreach (string marker in profile.Markers)
                Require(ContainsAscii(image.Bytes, marker), "capability");
            images.Add(profile.FileName, image);
        }

        foreach (NativeProfile profile in Profiles)
            Visit(profile.FileName, images, new HashSet<string>(StringComparer.Ordinal),
                new HashSet<string>(StringComparer.Ordinal));
    }

    private static void Visit(
        string fileName,
        IReadOnlyDictionary<string, PeImage> images,
        ISet<string> visiting,
        ISet<string> visited)
    {
        if (visited.Contains(fileName))
            return;
        Require(visiting.Add(fileName), "graph cycle");
        NativeProfile profile = Profiles.Single(candidate =>
            StringEquals(candidate.FileName, fileName));
        foreach (string dependency in profile.Dependencies)
        {
            Require(images.ContainsKey(dependency), "dependency");
            Visit(dependency, images, visiting, visited);
        }
        visiting.Remove(fileName);
        visited.Add(fileName);
    }

    private static PeImage ParsePe(FileStream stream)
    {
        byte[] bytes = ReadAllBytes(stream);
        Require(bytes.Length >= 64 && ReadUInt16(bytes, 0) == 0x5a4d, "pe header");
        int pe = ReadInt32(bytes, 0x3c);
        Require(pe > 0 && pe <= bytes.Length - 24 && ReadUInt32(bytes, pe) == 0x00004550, "pe signature");
        ushort machine = ReadUInt16(bytes, pe + 4);
        ushort sectionCount = ReadUInt16(bytes, pe + 6);
        uint timestamp = ReadUInt32(bytes, pe + 8);
        ushort optionalSize = ReadUInt16(bytes, pe + 20);
        ushort characteristics = ReadUInt16(bytes, pe + 22);
        int optional = pe + 24;
        Require(optionalSize >= 112 && optional + optionalSize <= bytes.Length, "optional header");
        ushort optionalMagic = ReadUInt16(bytes, optional);
        Require(optionalMagic == 523, "pe64");
        ulong imageBase = ReadUInt64(bytes, optional + 24);
        ushort subsystem = ReadUInt16(bytes, optional + 68);
        ushort dllCharacteristics = ReadUInt16(bytes, optional + 70);
        uint directoryCount = ReadUInt32(bytes, optional + 108);
        Require(directoryCount >= 16, "directories");
        Require(optional + 112 + (directoryCount * 8L) <= optional + optionalSize, "directory bounds");

        int sectionTable = optional + optionalSize;
        Require(sectionCount > 0 && sectionTable + (sectionCount * 40L) <= bytes.Length, "sections");
        var sections = new PeSection[sectionCount];
        for (int index = 0; index < sectionCount; index++)
        {
            int offset = sectionTable + (index * 40);
            sections[index] = new PeSection(
                ReadUInt32(bytes, offset + 8),
                ReadUInt32(bytes, offset + 12),
                ReadUInt32(bytes, offset + 16),
                ReadUInt32(bytes, offset + 20));
        }

        (uint exportRva, uint exportSize) = ReadDirectory(bytes, optional, 0);
        Require(exportRva != 0 && exportSize != 0, "exports");
        int exportOffset = RvaToOffset(bytes, sections, exportRva);
        Require(exportOffset + 40 <= bytes.Length, "export directory");
        uint exportCount = ReadUInt32(bytes, exportOffset + 24);
        int namesRva = checked((int)ReadUInt32(bytes, exportOffset + 32));
        int namesOffset = RvaToOffset(bytes, sections, (uint)namesRva);
        Require(exportCount <= 100_000 && namesOffset + (exportCount * 4L) <= bytes.Length, "export names");
        var exports = new HashSet<string>(StringComparer.Ordinal);
        for (int index = 0; index < exportCount; index++)
        {
            uint nameRva = ReadUInt32(bytes, namesOffset + (index * 4));
            exports.Add(ReadAscii(bytes, RvaToOffset(bytes, sections, nameRva)));
        }

        var imports = new List<string>();
        (uint importRva, uint importSize) = ReadDirectory(bytes, optional, 1);
        if (importRva != 0)
        {
            int importOffset = RvaToOffset(bytes, sections, importRva);
            int limit = checked(importOffset + (int)Math.Min(importSize, (uint)(bytes.Length - importOffset)));
            for (int offset = importOffset; offset + 20 <= limit; offset += 20)
            {
                uint originalThunk = ReadUInt32(bytes, offset);
                uint nameRva = ReadUInt32(bytes, offset + 12);
                uint firstThunk = ReadUInt32(bytes, offset + 16);
                if (originalThunk == 0 && nameRva == 0 && firstThunk == 0)
                    break;
                Require(nameRva != 0, "import name");
                imports.Add(ReadAscii(bytes, RvaToOffset(bytes, sections, nameRva)));
            }
        }

        (_, uint securityLength) = ReadDirectory(bytes, optional, 4);
        (_, uint debugLength) = ReadDirectory(bytes, optional, 6);
        (_, uint delayLength) = ReadDirectory(bytes, optional, 13);
        return new PeImage(
            machine,
            optionalMagic,
            imageBase,
            subsystem,
            characteristics,
            dllCharacteristics,
            timestamp,
            exportCount,
            securityLength,
            debugLength,
            delayLength,
            imports.ToArray(),
            exports,
            bytes);
    }

    private static void InstallResolver()
    {
        if (resolverInstalled)
            return;
        NativeLibrary.SetDllImportResolver(typeof(FfmpegNativeLibrary).Assembly, ResolveLibrary);
        resolverInstalled = true;
    }

    private static nint ResolveLibrary(
        string libraryName,
        Assembly assembly,
        DllImportSearchPath? searchPath)
    {
        lock (Sync)
        {
            if (ActiveHandles.TryGetValue(libraryName, out nint handle) && handle != 0)
                return handle;
            throw FfmpegErrors.AbiMismatch();
        }
    }

    private static void ProbeNativeIdentity(QualifiedPackage package)
    {
        Require(unchecked((int)AvFormatNative.Version()) ==
            FfmpegAbiConstants.AvFormatApiVersion, "format version");
        Require(unchecked((int)AvCodecNative.Version()) ==
            FfmpegAbiConstants.AvCodecApiVersion, "codec version");
        Require(unchecked((int)AvUtilNative.Version()) ==
            FfmpegAbiConstants.AvUtilApiVersion, "util version");
        Require(unchecked((int)SwScaleNative.Version()) ==
            FfmpegAbiConstants.SwScaleApiVersion, "scale version");
        Require(unchecked((int)SwResampleProbeNative.Version()) ==
            FfmpegAbiConstants.SwResampleApiVersion, "resample version");
        Require(AvCodecNative.FindDecoder(AvCodecId.H264) != 0 &&
            AvCodecNative.FindDecoder(AvCodecId.Hevc) != 0, "decoder capability");

        Require(ReadNativeText(AvUtilNative.Configuration()) == package.Manifest.Configuration,
            "runtime configuration");
        Require(ContainsNativeText(AvFormatNative.Configuration(), "--enable-pthreads") &&
            ContainsNativeText(AvCodecNative.Configuration(), "--enable-libaom") &&
            ContainsNativeText(SwScaleNative.Configuration(), "--enable-shared"),
            "native configuration");
    }

    private static bool ContainsNativeText(byte* value, string text) =>
        ReadNativeText(value).Contains(text, StringComparison.Ordinal);

    private static string ReadNativeText(byte* value)
    {
        Require(value is not null, "native text");
        int length = 0;
        while (length < 16_384 && value[length] != 0)
            length++;
        Require(length < 16_384, "native text");
        return Encoding.ASCII.GetString(value, length);
    }

    private static string GetLoadedModulePath(nint handle)
    {
        foreach (ProcessModule module in Process.GetCurrentProcess().Modules)
        {
            if (module.BaseAddress == handle && module.FileName is { Length: > 0 })
                return Path.GetFullPath(module.FileName);
        }

        throw new InvalidOperationException("loaded module path");
    }

    private static bool ContainsAscii(byte[] bytes, string value)
    {
        byte[] needle = Encoding.ASCII.GetBytes(value);
        return bytes.AsSpan().IndexOf(needle) >= 0;
    }

    private static byte[] ReadAllBytes(FileStream stream)
    {
        stream.Position = 0;
        using var buffer = new MemoryStream(checked((int)stream.Length));
        stream.CopyTo(buffer);
        return buffer.ToArray();
    }

    private static void DisposeLocks(IEnumerable<FileStream> locks)
    {
        foreach (FileStream stream in locks.Reverse())
        {
            try
            {
                stream.Dispose();
            }
            catch
            {
            }
        }
    }

    private static int RvaToOffset(byte[] bytes, IReadOnlyList<PeSection> sections, uint rva)
    {
        foreach (PeSection section in sections)
        {
            ulong start = section.VirtualAddress;
            ulong size = Math.Max(section.VirtualSize, section.RawSize);
            if (rva < start || rva >= start + size)
                continue;
            long offset = section.RawOffset + (long)(rva - start);
            Require(offset >= 0 && offset < bytes.Length, "rva");
            return checked((int)offset);
        }
        Require(rva < (uint)bytes.Length, "rva headers");
        return checked((int)rva);
    }

    private static (uint Rva, uint Size) ReadDirectory(byte[] bytes, int optional, int index) =>
        (ReadUInt32(bytes, optional + 112 + (index * 8)),
            ReadUInt32(bytes, optional + 116 + (index * 8)));

    private static string ReadAscii(byte[] bytes, int offset)
    {
        Require(offset >= 0 && offset < bytes.Length, "ascii");
        int length = 0;
        while (offset + length < bytes.Length && bytes[offset + length] != 0 && length < 1024)
            length++;
        Require(length < 1024 && offset + length < bytes.Length, "ascii terminator");
        return Encoding.ASCII.GetString(bytes, offset, length);
    }

    private static string Sha256(ReadOnlySpan<byte> bytes) =>
        Convert.ToHexString(SHA256.HashData(bytes));

    private static void RejectReparse(string path)
    {
        string? current = Path.GetFullPath(path);
        while (current is not null)
        {
            if (Path.Exists(current))
            {
                Require((File.GetAttributes(current) & FileAttributes.ReparsePoint) == 0,
                    "reparse");
            }

            current = Directory.GetParent(current)?.FullName;
        }
    }

    private static bool IsContainedBy(string path, string directory)
    {
        string fullPath = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
        string fullDirectory = Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory));
        return fullPath.StartsWith(
            fullDirectory + Path.DirectorySeparatorChar,
            StringComparison.OrdinalIgnoreCase);
    }

    private static void RequireAdmittedModulesAtRoot(string ridRoot)
    {
        foreach (ProcessModule module in Process.GetCurrentProcess().Modules)
        {
            string? moduleName = module.ModuleName;
            string baseName = Path.GetFileNameWithoutExtension(moduleName);
            if (!LoadOrder.Any(fileName => StringEquals(
                    Path.GetFileNameWithoutExtension(fileName), baseName)))
                continue;

            string actualPath = module.FileName;
            Require(!string.IsNullOrWhiteSpace(actualPath), "foreign module");
            actualPath = Path.GetFullPath(actualPath);
            string expectedPath = Path.GetFullPath(Path.Combine(ridRoot, baseName + ".dll"));
            Require(IsContainedBy(actualPath, ridRoot) &&
                StringEquals(actualPath, expectedPath), "foreign module");
        }
    }

    [LibraryImport("kernel32.dll", EntryPoint = "LoadLibraryExW", SetLastError = true,
        StringMarshalling = StringMarshalling.Utf16)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial nint LoadLibraryEx(string path, nint reserved, uint flags);

    private static bool StringEquals(string left, string right) =>
        string.Equals(left, right, StringComparison.OrdinalIgnoreCase);

    private static void RequireInt(JsonElement element, string name, int expected)
    {
        Require(element.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind == JsonValueKind.Number && value.GetInt32() == expected,
            name);
    }

    private static void RequireLong(JsonElement element, string name, long expected)
    {
        Require(element.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind == JsonValueKind.Number && value.GetInt64() == expected,
            name);
    }

    private static void RequireString(JsonElement element, string name, string expected) =>
        Require(RequireString(element, name) == expected, name);

    private static string RequireString(JsonElement element, string name)
    {
        Require(element.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind == JsonValueKind.String, name);
        return value.GetString()!;
    }

    private static void RequireStringArray(JsonElement element, string[] expected)
    {
        Require(element.ValueKind == JsonValueKind.Array &&
            element.GetArrayLength() == expected.Length, "array");
        int index = 0;
        foreach (JsonElement item in element.EnumerateArray())
            Require(item.ValueKind == JsonValueKind.String &&
                item.GetString() == expected[index++], "array item");
    }

    private static ushort ReadUInt16(byte[] bytes, int offset)
    {
        Require((uint)offset <= bytes.Length - 2, "bounds");
        return (ushort)(bytes[offset] | (bytes[offset + 1] << 8));
    }

    private static int ReadInt32(byte[] bytes, int offset) =>
        unchecked((int)ReadUInt32(bytes, offset));

    private static uint ReadUInt32(byte[] bytes, int offset)
    {
        Require((uint)offset <= bytes.Length - 4, "bounds");
        return (uint)(bytes[offset] |
            (bytes[offset + 1] << 8) |
            (bytes[offset + 2] << 16) |
            (bytes[offset + 3] << 24));
    }

    private static ulong ReadUInt64(byte[] bytes, int offset) =>
        ReadUInt32(bytes, offset) | ((ulong)ReadUInt32(bytes, offset + 4) << 32);

    private static void CheckLayout<T>(
        int size,
        int alignment,
        params (string Field, int Offset)[] fields)
    {
        StructLayoutAttribute? layout = typeof(T).StructLayoutAttribute;
        Require(layout is not null && layout.Value == LayoutKind.Explicit &&
            layout.Pack == alignment, "layout pack");
        Require(Marshal.SizeOf<T>() == size, "layout size");
        foreach ((string field, int offset) in fields)
            Require(checked((int)Marshal.OffsetOf<T>(field)) == offset, "layout offset");
    }

    private static void Require(bool condition, string reason)
    {
        if (!condition)
            throw new InvalidDataException(reason);
    }

    private static NativeProfile[] CreateProfiles() =>
    [
        new("avformat-61.dll", 19_631_104, "6A7EE7DBCA81A1234BE8E6290D00671F596289823DBB5ED1D5636A8D2025C517",
            FfmpegAbiConstants.AvFormatAbiMajor, FfmpegAbiConstants.AvFormatApiVersion,
            190, ["avcodec-61.dll", "avutil-59.dll"],
            [
                "av_find_best_stream", "av_read_frame", "av_seek_frame",
                "avformat_alloc_context", "avformat_close_input",
                "avformat_configuration", "avformat_find_stream_info",
                "avformat_free_context", "avformat_license",
                "avformat_network_deinit", "avformat_network_init",
                "avformat_open_input", "avformat_version",
            ],
            ["av_register_all", "av_write_header"],
            ["Matroska", "mov,mp4,3gp,3g2", "RTSP", "TCP", "UDP", "file"]),
        new("avcodec-61.dll", 62_296_064, "D8D62AA7CA0B339C1EB4471B2C90F0B75711A0B6F98BAAB8DA39919A352A4F3B",
            FfmpegAbiConstants.AvCodecAbiMajor, FfmpegAbiConstants.AvCodecApiVersion,
            273, ["avutil-59.dll", "swresample-5.dll"],
            [
                "av_packet_alloc", "av_packet_free", "av_packet_unref",
                "avcodec_alloc_context3", "avcodec_configuration",
                "avcodec_find_decoder", "avcodec_flush_buffers",
                "avcodec_free_context", "avcodec_license", "avcodec_open2",
                "avcodec_parameters_to_context", "avcodec_receive_frame",
                "avcodec_send_packet", "avcodec_version",
            ],
            ["avcodec_register_all"], ["H.264", "HEVC", "yuv420p"]),
        new("avutil-59.dll", 2_802_176, "9194AE96CD878D57CF8663848F335E799FEF50E93D3054E43A2156203DFC4A51",
            FfmpegAbiConstants.AvUtilAbiMajor, FfmpegAbiConstants.AvUtilApiVersion,
            599, [],
            [
                "av_dict_free", "av_dict_set", "av_display_rotation_get",
                "av_frame_alloc", "av_frame_free", "av_frame_unref",
                "av_opt_set", "av_rescale_q", "av_strerror",
                "avutil_configuration", "avutil_license", "avutil_version",
            ],
            [], ["rgb24", "yuv420p"]),
        new("swscale-8.dll", 703_488, "2A11BD8BFF2F4B57B6BFCEB50AA6715E6B6BFA9974FFC7E50E779B8CF176FA33",
            FfmpegAbiConstants.SwScaleAbiMajor, FfmpegAbiConstants.SwScaleApiVersion,
            31, ["avutil-59.dll"],
            [
                "sws_freeContext", "sws_getCachedContext", "sws_getContext",
                "sws_scale", "swscale_configuration", "swscale_license",
                "swscale_version",
            ],
            [], []),
        new("swresample-5.dll", 658_944, "31B339FEBBB419E106B3F32E6D0CC9CCB936E051965532780F7E82126BB9EC9C",
            FfmpegAbiConstants.SwResampleAbiMajor, FfmpegAbiConstants.SwResampleApiVersion,
            23, ["avutil-59.dll"],
            [
                "swr_alloc", "swr_alloc_set_opts2", "swr_convert", "swr_free",
                "swr_init", "swresample_configuration", "swresample_license",
                "swresample_version",
            ],
            [], []),
    ];

    private sealed record QualifiedPackage(
        string RidRoot,
        IReadOnlyDictionary<string, string> Paths,
        ManifestContract Manifest);

    private sealed record PackageLocation(string PackageRoot, string RidRoot);

    private sealed record ManifestContract(string Configuration);

    private sealed record NativeProfile(
        string FileName,
        long Length,
        string Sha256,
        int AbiMajor,
        int PackedVersion,
        int ExportCount,
        string[] Dependencies,
        string[] RequiredExports,
        string[] ForbiddenExports,
        string[] Markers);

    private readonly record struct RetainedModule(nint Handle, string Path);

    private sealed record PeImage(
        ushort Machine,
        ushort OptionalMagic,
        ulong ImageBase,
        ushort Subsystem,
        ushort Characteristics,
        ushort DllCharacteristics,
        uint Timestamp,
        uint ExportCount,
        uint SecurityDirectoryLength,
        uint DebugDirectoryLength,
        uint DelayImportDirectoryLength,
        string[] Imports,
        HashSet<string> Exports,
        byte[] Bytes);

    private readonly record struct PeSection(
        uint VirtualSize,
        uint VirtualAddress,
        uint RawSize,
        uint RawOffset);
}
