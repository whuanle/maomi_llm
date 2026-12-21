using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Microsoft.Win32.SafeHandles;

namespace Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static unsafe partial class FfmpegLinuxNativeLibrary
{
    private const string RequiredRid = "linux-x64";
    private const string ManifestFileName = "FFMPEG-VENDOR-MANIFEST.json";
    private const string ExpectedManifestSha256 =
        "59E7406112A543F2EA49AD4DCEC09762DC795DD52CF6EEDF464F15C6B7EFFEDB";
    private const string ConfigurationHash =
        "FA28C2287F448FBC2DFBACE58DC53B32106A311C6BF5039403E4C2890E5CA900";
    private const string ExpectedConfiguration =
        "--prefix=/ffbuild/prefix --pkg-config-flags=--static --pkg-config=pkg-config " +
        "--cross-prefix=x86_64-ffbuild-linux-gnu- --arch=x86_64 --target-os=linux " +
        "--enable-version3 --disable-debug --enable-shared --disable-static --enable-iconv " +
        "--enable-zlib --enable-libfreetype --enable-libfribidi --enable-gmp --enable-libxml2 " +
        "--enable-openssl --enable-lzma --enable-fontconfig --enable-libharfbuzz --enable-libvorbis " +
        "--enable-opencl --enable-libpulse --enable-libvmaf --enable-libxcb --enable-xlib " +
        "--enable-amf --enable-libaom --enable-libaribb24 --disable-avisynth --enable-chromaprint " +
        "--enable-libdav1d --disable-libdavs2 --disable-libdvdread --disable-libdvdnav " +
        "--disable-libfdk-aac --enable-ffnvcodec --enable-cuda-llvm --disable-frei0r " +
        "--enable-libgme --enable-libkvazaar --enable-libaribcaption --enable-libass " +
        "--enable-libbluray --enable-libjxl --enable-libmp3lame --enable-libopus --enable-librist " +
        "--enable-libssh --enable-libtheora --enable-libvpx --enable-libwebp --enable-libzmq " +
        "--enable-lv2 --enable-libvpl --enable-openal --enable-libopencore-amrnb " +
        "--enable-libopencore-amrwb --enable-libopenh264 --enable-libopenjpeg --enable-libopenmpt " +
        "--enable-librav1e --disable-librubberband --disable-schannel --enable-sdl2 " +
        "--enable-libsnappy --enable-libsoxr --enable-libsrt --enable-libsvtav1 " +
        "--enable-libtwolame --enable-libuavs3d --enable-libdrm --enable-vaapi " +
        "--disable-libvidstab --enable-vulkan --enable-libshaderc --enable-libplacebo " +
        "--enable-libvvenc --disable-libx264 --disable-libx265 --disable-libxavs2 " +
        "--disable-libxvid --enable-libzimg --enable-libzvbi --extra-cflags=-DLIBTWOLAME_STATIC " +
        "--extra-cxxflags= --extra-libs='-ldl -lgomp' --extra-ldflags=-pthread " +
        "--extra-ldexeflags='-pie -Wl,-rpath=\\$$ORIGIN -Wl,-rpath=\\$$ORIGIN/../lib' " +
        "--cc=x86_64-ffbuild-linux-gnu-gcc --cxx=x86_64-ffbuild-linux-gnu-g++ " +
        "--ar=x86_64-ffbuild-linux-gnu-gcc-ar --ranlib=x86_64-ffbuild-linux-gnu-gcc-ranlib " +
        "--nm=x86_64-ffbuild-linux-gnu-gcc-nm --extra-version=20250331";

    private static readonly object Sync = new();
    private static readonly NativeProfile[] Profiles = CreateProfiles();
    private static readonly string[] LoadOrder =
    [
        "libavutil.so.59",
        "libswresample.so.5",
        "libswscale.so.8",
        "libavcodec.so.61",
        "libavformat.so.61",
    ];
    private static readonly Dictionary<string, nint> ActiveHandles =
        new(StringComparer.Ordinal);
    private static readonly List<RetainedModule> RetainedModules = [];
    private static IReadOnlyList<string> loadedPaths = Array.Empty<string>();
    private static string? loadedRoot;
    private static bool resolverInstalled;
    private static bool networkInitialized;
    private static bool shutdown;
    private static int activeLifetimeCount;
    private static int networkInitializationCount;
    private static int networkDeinitializationCount;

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

    internal static FfmpegNativeLifetime Initialize(
        string packageRoot,
        string rid,
        FfmpegVideoOptions options,
        FfmpegRtspOptions? rtspOptions)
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
                    ValidateHostRid(rid);
                    PackageLocation location = LocatePackage(packageRoot);
                    Require(PathEquals(loadedRoot, location.RidRoot), "root");
                    activeLifetimeCount++;
                    return FfmpegNativeLifetime.Create();
                }
                catch
                {
                    throw FfmpegErrors.AbiMismatch();
                }
            }

            bool moduleLoaded = false;
            try
            {
                ValidateHostRid(rid);
                PackageLocation location = LocatePackage(packageRoot);
                using var locks = new PackageLockBundle();
                QualifiedPackage package = QualifyPackage(location, locks);
                var loaded = new Dictionary<string, string>(StringComparer.Ordinal);
                foreach (string fileName in LoadOrder)
                {
                    ValidateExactContents(package.RidRoot, package.Paths);
                    ValidateLockedHashes(package.Locks);
                    string path = package.Paths[fileName];
                    string descriptorPath = GetDescriptorPath(package.Locks[fileName]);
                    nint handle = NativeLibrary.Load(descriptorPath);
                    Require(handle != 0, "load");
                    moduleLoaded = true;
                    RetainedModules.Add(new RetainedModule(handle, path));
                    string logicalName = Profiles.Single(profile => profile.FileName == fileName)
                        .LogicalName;
                    ActiveHandles[logicalName] = handle;
                    ActiveHandles[fileName] = handle;
                    NativeProfile profile = Profiles.Single(candidate => candidate.FileName == fileName);
                    Require(NativeLibrary.TryGetExport(handle, profile.RequiredExports[0], out nint symbol),
                        "export");
                    Require(GetLoadedPath(symbol, descriptorPath)
                        .Equals(path, StringComparison.Ordinal), "loaded path");
                    Require(profile.RequiredExports.All(export =>
                        NativeLibrary.TryGetExport(handle, export, out _)), "exports");
                    RequireAdmittedModulesAtRoot(package.RidRoot, final: false);
                    loaded.Add(fileName, path);
                }

                InstallResolver();
                ProbeNativeIdentity(package.Manifest);
                ValidateLockedHashes(package.Locks);
                ValidateExactContents(package.RidRoot, package.Paths);
                RequireAdmittedModulesAtRoot(package.RidRoot, final: true);
                networkInitializationCount++;
                Require(AvFormatNative.NetworkInit() == 0, "network initialization");
                networkInitialized = true;
                ValidateLockedHashes(package.Locks);
                ValidateExactContents(package.RidRoot, package.Paths);
                RequireAdmittedModulesAtRoot(package.RidRoot, final: true);

                loadedPaths = Array.AsReadOnly(Profiles
                    .Select(profile => loaded[profile.FileName])
                    .OrderBy(Path.GetFileName, StringComparer.Ordinal)
                    .ToArray());
                loadedRoot = package.RidRoot;
                activeLifetimeCount = 1;
                return FfmpegNativeLifetime.Create();
            }
            catch
            {
                if (moduleLoaded || RetainedModules.Count != 0)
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

    private static void ValidateHostRid(string rid)
    {
        Require(rid == RequiredRid, "rid");
        Require(OperatingSystem.IsLinux() &&
            RuntimeInformation.OSArchitecture == Architecture.X64, "host");
    }

    private static PackageLocation LocatePackage(string packageRoot)
    {
        Require(!string.IsNullOrWhiteSpace(packageRoot), "root");
        string fullPackageRoot = Path.TrimEndingDirectorySeparator(Path.GetFullPath(packageRoot));
        string ridRoot = Path.GetFullPath(Path.Combine(
            fullPackageRoot, "runtimes", RequiredRid, "native"));
        Require(IsContainedBy(ridRoot, fullPackageRoot), "root");
        EnsureNoLinks(ridRoot);
        return new PackageLocation(fullPackageRoot, ridRoot);
    }

    private static QualifiedPackage QualifyPackage(
        PackageLocation location,
        PackageLockBundle locks)
    {
        FfmpegNativeLibrary.ValidateManagedAbi();
        Dictionary<string, string> paths = CreateExpectedPaths(location.RidRoot);
        ValidateExactContents(location.RidRoot, paths);
        var fileLocks = new Dictionary<string, SafeFileHandle>(StringComparer.Ordinal);
        foreach ((string fileName, string path) in paths)
        {
            EnsureNoLinks(path);
            SafeFileHandle handle = File.OpenHandle(
                path,
                FileMode.Open,
                FileAccess.Read,
                FileShare.Read,
                FileOptions.RandomAccess);
            locks.Add(handle);
            Require(Flock(handle.DangerousGetHandle(), 1 | 4) == 0, "lock");
            Require(PathEquals(GetFinalPath(handle), path), "lock identity");
            fileLocks.Add(fileName, handle);
        }

        byte[] manifestBytes = CanonicalizeManifestLineEndings(
            ReadAllBytes(fileLocks[ManifestFileName]));
        Require(Sha256(manifestBytes) == ExpectedManifestSha256, "manifest hash");
        ManifestContract manifest = ValidateManifest(manifestBytes);
        ValidateLockedHashes(fileLocks);
        ValidateElfGraph(fileLocks);
        return new QualifiedPackage(location.RidRoot, paths, manifest, fileLocks);
    }

    private static Dictionary<string, string> CreateExpectedPaths(string ridRoot)
    {
        var paths = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string fileName in Profiles.Select(profile => profile.FileName)
            .Append(ManifestFileName)
            .Order(StringComparer.Ordinal))
        {
            string path = Path.GetFullPath(Path.Combine(ridRoot, fileName));
            Require(IsContainedBy(path, ridRoot), "path");
            paths.Add(fileName, path);
        }
        return paths;
    }

    private static void ValidateExactContents(
        string ridRoot,
        IReadOnlyDictionary<string, string> paths)
    {
        EnsureNoLinks(ridRoot);
        string[] expected = paths.Keys.Order(StringComparer.Ordinal).ToArray();
        string[] actual = Directory.EnumerateFileSystemEntries(
                ridRoot, "*", SearchOption.TopDirectoryOnly)
            .Select(Path.GetFileName)
            .Select(name => name ?? string.Empty)
            .Order(StringComparer.Ordinal)
            .ToArray();
        Require(actual.SequenceEqual(expected, StringComparer.Ordinal), "entries");
        foreach (string path in paths.Values)
        {
            EnsureNoLinks(path);
            Require((File.GetAttributes(path) & FileAttributes.Directory) == 0 &&
                (File.GetAttributes(path) & FileAttributes.ReparsePoint) == 0, "file type");
        }
    }

    private static ManifestContract ValidateManifest(ReadOnlyMemory<byte> manifestBytes)
    {
        using JsonDocument document = JsonDocument.Parse(manifestBytes, new JsonDocumentOptions
        {
            AllowTrailingCommas = false,
            CommentHandling = JsonCommentHandling.Disallow,
            MaxDepth = 16,
        });
        JsonElement root = document.RootElement;
        RequireInt(root, "schemaVersion", 1);
        RequireString(root, "profile", "maomi-ffmpeg-linux-x64-lgpl-v1");
        RequireString(root, "linkage", "shared");
        RequireString(root, "architecture", RequiredRid);
        RequireString(root, "ffmpegVersion", FfmpegAbiConstants.FfmpegVersion);
        RequireString(root, "buildIdentity", FfmpegAbiConstants.BuildIdentity);
        RequireString(root, "sourceRevision", FfmpegAbiConstants.SourceRevision);
        RequireString(root, "spdxLicense", "LGPL-3.0-or-later");
        RequireString(root, "archiveSha256",
            "2D3E7E1C5E960EE9424037F4A94BB17E3B1BAEAE5B948F8C1991B66C0843398D");
        RequireString(root, "configurationSha256", ConfigurationHash);
        RequireStringArray(root.GetProperty("requiredConfigurationTokens"),
        [
            "--target-os=linux", "--arch=x86_64", "--enable-version3", "--enable-shared",
            "--disable-static", "--enable-libaom", "--enable-libopenh264", "--enable-vaapi",
        ]);
        RequireStringArray(root.GetProperty("forbiddenConfigurationTokens"),
            ["--enable-gpl", "--enable-static"]);
        RequireStringArray(root.GetProperty("licenseMarkers"),
        [
            "libavutil license: LGPL version 3 or later",
            "libavcodec license: LGPL version 3 or later",
            "libavformat license: LGPL version 3 or later",
            "libswscale license: LGPL version 3 or later",
            "libswresample license: LGPL version 3 or later",
        ]);

        JsonElement libraries = root.GetProperty("libraries");
        Require(libraries.ValueKind == JsonValueKind.Array &&
            libraries.GetArrayLength() == Profiles.Length, "libraries");
        for (int index = 0; index < Profiles.Length; index++)
        {
            NativeProfile profile = Profiles[index];
            JsonElement library = libraries[index];
            RequireString(library, "fileName", profile.FileName);
            RequireLong(library, "length", profile.Length);
            RequireString(library, "sha256", profile.Sha256);
            RequireString(library, "soname", profile.FileName);
            RequireStringArray(library.GetProperty("needed"), profile.Needed);
            RequireInt(library, "dynamicExportCount", profile.ExportCount);
        }
        Require(Sha256(Encoding.ASCII.GetBytes(ExpectedConfiguration)) == ConfigurationHash,
            "configuration profile");
        return new ManifestContract(ExpectedConfiguration);
    }

    private static void ValidateLockedHashes(
        IReadOnlyDictionary<string, SafeFileHandle> locks)
    {
        foreach (NativeProfile profile in Profiles)
        {
            byte[] bytes = ReadAllBytes(locks[profile.FileName]);
            Require(bytes.LongLength == profile.Length && Sha256(bytes) == profile.Sha256,
                "file hash");
        }
    }

    private static void ValidateElfGraph(
        IReadOnlyDictionary<string, SafeFileHandle> locks)
    {
        foreach (NativeProfile profile in Profiles)
        {
            byte[] bytes = ReadAllBytes(locks[profile.FileName]);
            FfmpegLinuxElf.ElfImage image = FfmpegLinuxElf.Parse(bytes);
            Require(image.Soname == profile.FileName, "soname");
            Require(image.Needed.SequenceEqual(profile.Needed, StringComparer.Ordinal), "needed");
            Require(image.Exports.Count == profile.ExportCount, "export count");
            Require(profile.RequiredExports.All(image.Exports.Contains), "exports");
            Require(!profile.ForbiddenExports.Any(image.Exports.Contains), "forbidden exports");
            foreach (string marker in profile.Markers)
                Require(ContainsAscii(bytes, marker), "capability");
        }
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
            if (ActiveHandles.TryGetValue(libraryName, out nint handle))
                return handle;
            if (Profiles.Any(profile => profile.LogicalName == libraryName))
                throw FfmpegErrors.AbiMismatch();
            return 0;
        }
    }

    private static void ProbeNativeIdentity(ManifestContract manifest)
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
        Require(ReadNativeText(AvUtilNative.Configuration()) == manifest.Configuration &&
            ReadNativeText(AvFormatNative.Configuration()) == manifest.Configuration &&
            ReadNativeText(AvCodecNative.Configuration()) == manifest.Configuration &&
            ReadNativeText(SwScaleNative.Configuration()) == manifest.Configuration,
            "native configuration");
    }

    private static string ReadNativeText(byte* value)
    {
        Require(value is not null, "native text");
        int length = 0;
        while (length < 16_384 && value[length] != 0)
            length++;
        Require(length < 16_384, "native text");
        return Encoding.ASCII.GetString(value, length);
    }

    private static void RequireAdmittedModulesAtRoot(string ridRoot, bool final)
    {
        var admitted = Profiles.ToDictionary(profile => profile.FileName, StringComparer.Ordinal);
        var found = new HashSet<string>(StringComparer.Ordinal);
        foreach (string line in File.ReadLines("/proc/self/maps"))
        {
            int pathOffset = line.IndexOf('/');
            if (pathOffset < 0)
                continue;
            string modulePath = line[pathOffset..];
            if (modulePath.EndsWith(" (deleted)", StringComparison.Ordinal))
                modulePath = modulePath[..^10];
            string fileName = Path.GetFileName(modulePath);
            if (!admitted.ContainsKey(fileName))
                continue;
            Require(PathEquals(modulePath, Path.Combine(ridRoot, fileName)), "foreign module");
            found.Add(fileName);
        }

        if (final)
            Require(found.SetEquals(admitted.Keys), "loaded modules");
    }

    private static string GetLoadedPath(nint symbol, string descriptorPath)
    {
        DlInfo info = default;
        Require(DlAddr(symbol, out info) != 0 && info.FileName != 0, "loaded path");
        string path = Marshal.PtrToStringUTF8(info.FileName)!;
        if (path.StartsWith("/proc/self/fd/", StringComparison.Ordinal))
        {
            Require(path.Equals(descriptorPath, StringComparison.Ordinal),
                "loaded descriptor");
            path = ReadLinkTarget(path);
            Require(!path.EndsWith(" (deleted)", StringComparison.Ordinal),
                "loaded path deleted");
        }

        return Path.GetFullPath(path);
    }

    private static string GetDescriptorPath(SafeFileHandle handle) =>
        $"/proc/self/fd/{handle.DangerousGetHandle().ToInt64()}";

    private static void EnsureNoLinks(string path)
    {
        string fullPath = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
        string? current = fullPath;
        while (current is not null)
        {
            FileSystemInfo info = Directory.Exists(current)
                ? new DirectoryInfo(current)
                : new FileInfo(current);
            Require(info.Exists, "path");
            Require(info.LinkTarget is null &&
                (info.Attributes & FileAttributes.ReparsePoint) == 0, "link");
            current = Path.GetDirectoryName(current);
        }
    }

    private static string GetFinalPath(SafeFileHandle handle)
    {
        return ReadLinkTarget(GetDescriptorPath(handle));
    }

    private static string ReadLinkTarget(string path)
    {
        byte[] buffer = new byte[4096];
        fixed (byte* pointer = buffer)
        {
            nint length = ReadLink(
                path,
                pointer,
                (nuint)buffer.Length);
            Require(length > 0 && length < buffer.Length, "final path");
            return Encoding.UTF8.GetString(pointer, checked((int)length));
        }
    }

    private static byte[] ReadAllBytes(SafeFileHandle handle)
    {
        long length = RandomAccess.GetLength(handle);
        Require(length >= 0 && length <= int.MaxValue, "lock length");
        byte[] bytes = GC.AllocateUninitializedArray<byte>(checked((int)length));
        long offset = 0;
        while (offset < length)
        {
            int read = RandomAccess.Read(handle, bytes.AsSpan(checked((int)offset)), offset);
            Require(read > 0, "lock read");
            offset += read;
        }
        return bytes;
    }

    private static byte[] CanonicalizeManifestLineEndings(byte[] bytes)
    {
        bool sawLf = false;
        bool sawCrLf = false;
        int crLfCount = 0;
        for (int index = 0; index < bytes.Length; index++)
        {
            if (bytes[index] == (byte)'\r')
            {
                Require(index + 1 < bytes.Length && bytes[index + 1] == (byte)'\n',
                    "manifest line ending");
                sawCrLf = true;
                crLfCount++;
                index++;
            }
            else if (bytes[index] == (byte)'\n')
            {
                sawLf = true;
            }
        }

        Require(!(sawLf && sawCrLf), "manifest line endings");
        if (crLfCount == 0)
            return bytes;
        byte[] canonical = new byte[bytes.Length - crLfCount];
        int destination = 0;
        foreach (byte value in bytes)
        {
            if (value != (byte)'\r')
                canonical[destination++] = value;
        }
        return canonical;
    }

    private static string Sha256(ReadOnlySpan<byte> bytes) =>
        Convert.ToHexString(SHA256.HashData(bytes));

    private static bool ContainsAscii(byte[] bytes, string value) =>
        bytes.AsSpan().IndexOf(Encoding.ASCII.GetBytes(value)) >= 0;

    private static bool IsContainedBy(string path, string directory)
    {
        string fullPath = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
        string fullDirectory = Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory));
        return fullPath.StartsWith(fullDirectory + Path.DirectorySeparatorChar,
            StringComparison.Ordinal);
    }

    private static bool PathEquals(string left, string right) =>
        string.Equals(Path.TrimEndingDirectorySeparator(Path.GetFullPath(left)),
            Path.TrimEndingDirectorySeparator(Path.GetFullPath(right)),
            StringComparison.Ordinal);

    private static void RequireString(JsonElement element, string name, string expected) =>
        Require(RequireString(element, name) == expected, name);

    private static string RequireString(JsonElement element, string name)
    {
        Require(element.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind == JsonValueKind.String, name);
        return value.GetString()!;
    }

    private static void RequireInt(JsonElement element, string name, int expected)
    {
        Require(element.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind == JsonValueKind.Number && value.GetInt32() == expected, name);
    }

    private static void RequireLong(JsonElement element, string name, long expected)
    {
        Require(element.TryGetProperty(name, out JsonElement value) &&
            value.ValueKind == JsonValueKind.Number && value.GetInt64() == expected, name);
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

    private static void Require(bool condition, string reason)
    {
        if (!condition)
            throw new InvalidDataException(reason);
    }

    private static NativeProfile[] CreateProfiles() =>
    [
        new("libavformat.so.61", "avformat-61", 21_832_640,
            "84E7EB7F4092DCEB4CE799E47F2E47F2D681F3FDCA3F17D618BB7A4D162DE342",
            FfmpegAbiConstants.AvFormatAbiMajor, FfmpegAbiConstants.AvFormatApiVersion, 159,
            ["libavcodec.so.61", "libavutil.so.59"],
            ["libm.so.6", "libavcodec.so.61", "libavutil.so.59", "libdl.so.2",
                "libpthread.so.0", "libc.so.6", "ld-linux-x86-64.so.2", "libgcc_s.so.1"],
            ["av_find_best_stream", "av_read_frame", "av_seek_frame", "avformat_alloc_context",
                "avformat_close_input", "avformat_configuration", "avformat_find_stream_info",
                "avformat_free_context", "avformat_license", "avformat_network_deinit",
                "avformat_network_init", "avformat_open_input", "avformat_version"],
            ["av_register_all", "av_write_header"],
            ["Matroska", "mov,mp4,3gp,3g2", "RTSP", "TCP", "UDP", "file"]),
        new("libavcodec.so.61", "avcodec-61", 63_403_760,
            "903C3DFAA7414F3E23CB5123FB2C97AA05CD5B1547F5DB6F4E2C0126DAC60430",
            FfmpegAbiConstants.AvCodecAbiMajor, FfmpegAbiConstants.AvCodecApiVersion, 169,
            ["libavutil.so.59", "libswresample.so.5"],
            ["libm.so.6", "libswresample.so.5", "libavutil.so.59", "libpthread.so.0",
                "libc.so.6", "ld-linux-x86-64.so.2", "libdl.so.2", "libgcc_s.so.1"],
            ["av_packet_alloc", "av_packet_free", "av_packet_unref", "avcodec_alloc_context3",
                "avcodec_configuration", "avcodec_find_decoder", "avcodec_flush_buffers",
                "avcodec_free_context", "avcodec_license", "avcodec_open2",
                "avcodec_parameters_to_context", "avcodec_receive_frame", "avcodec_send_packet",
                "avcodec_version"],
            ["avcodec_register_all"], ["H.264", "HEVC", "yuv420p"]),
        new("libavutil.so.59", "avutil-59", 7_507_640,
            "8F489BF1459A5F359068C3A15E5F52A7B8870B4AB2F750A0C003EE721F1F8FF3",
            FfmpegAbiConstants.AvUtilAbiMajor, FfmpegAbiConstants.AvUtilApiVersion, 600,
            [],
            ["libm.so.6", "libdl.so.2", "libpthread.so.0", "libc.so.6", "ld-linux-x86-64.so.2"],
            ["av_dict_free", "av_dict_set", "av_display_rotation_get", "av_frame_alloc",
                "av_frame_free", "av_frame_unref", "av_opt_set", "av_rescale_q", "av_strerror",
                "avutil_configuration", "avutil_license", "avutil_version"],
            [], ["rgb24", "yuv420p"]),
        new("libswscale.so.8", "swscale-8", 636_888,
            "76CFBC3BC15E0980273247704A1D2320466CD263392986F514271994A1E0DF9D",
            FfmpegAbiConstants.SwScaleAbiMajor, FfmpegAbiConstants.SwScaleApiVersion, 32,
            ["libavutil.so.59"],
            ["libm.so.6", "libavutil.so.59", "libpthread.so.0", "libc.so.6"],
            ["sws_freeContext", "sws_getCachedContext", "sws_getContext", "sws_scale",
                "swscale_configuration", "swscale_license", "swscale_version"],
            [], []),
        new("libswresample.so.5", "swresample-5", 437_192,
            "BFB10E88AEF4055B68CC07F2BE3AFC72C954058C509535CDAA7FE51739E0BE2D",
            FfmpegAbiConstants.SwResampleAbiMajor, FfmpegAbiConstants.SwResampleApiVersion, 24,
            ["libavutil.so.59"],
            ["libm.so.6", "libavutil.so.59", "libc.so.6"],
            ["swr_alloc", "swr_alloc_set_opts2", "swr_convert", "swr_free", "swr_init",
                "swresample_configuration", "swresample_license", "swresample_version"],
            [], []),
    ];

    private sealed class PackageLockBundle : IDisposable
    {
        private readonly List<SafeFileHandle> handles = [];

        internal void Add(SafeFileHandle handle) => handles.Add(handle);

        public void Dispose()
        {
            for (int index = handles.Count - 1; index >= 0; index--)
                handles[index].Dispose();
        }
    }

    private sealed record PackageLocation(string PackageRoot, string RidRoot);

    private sealed record QualifiedPackage(
        string RidRoot,
        IReadOnlyDictionary<string, string> Paths,
        ManifestContract Manifest,
        IReadOnlyDictionary<string, SafeFileHandle> Locks);

    private sealed record ManifestContract(string Configuration);

    private sealed record NativeProfile(
        string FileName,
        string LogicalName,
        long Length,
        string Sha256,
        int AbiMajor,
        int PackedVersion,
        int ExportCount,
        string[] Dependencies,
        string[] Needed,
        string[] RequiredExports,
        string[] ForbiddenExports,
        string[] Markers);

    private readonly record struct RetainedModule(nint Handle, string Path);

    [StructLayout(LayoutKind.Sequential)]
    private struct DlInfo
    {
        internal nint FileName;
        internal nint BaseAddress;
        internal nint SymbolName;
        internal nint SymbolAddress;
    }

    [LibraryImport("libc", EntryPoint = "flock", SetLastError = true)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial int Flock(nint fileDescriptor, int operation);

    [LibraryImport("libc", EntryPoint = "readlink", SetLastError = true,
        StringMarshalling = StringMarshalling.Utf8)]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial nint ReadLink(string path, byte* buffer, nuint bufferSize);

    [LibraryImport("libdl.so.2", EntryPoint = "dladdr")]
    [UnmanagedCallConv(CallConvs = [typeof(CallConvCdecl)])]
    private static partial int DlAddr(nint address, out DlInfo info);
}
