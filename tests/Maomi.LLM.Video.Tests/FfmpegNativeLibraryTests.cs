using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static class FfmpegNativeLibraryTests
{
    private static readonly string[] NativeFiles =
    [
        "avformat-61.dll",
        "avcodec-61.dll",
        "avutil-59.dll",
        "swscale-8.dll",
        "swresample-5.dll",
        "FFMPEG-VENDOR-MANIFEST.json",
    ];

    private static readonly string[] LinuxNativeFiles =
    [
        "libavformat.so.61",
        "libavcodec.so.61",
        "libavutil.so.59",
        "libswscale.so.8",
        "libswresample.so.5",
        "FFMPEG-VENDOR-MANIFEST.json",
    ];

    public static void Run()
    {
        if (OperatingSystem.IsWindows())
        {
            RunWindows();
            return;
        }

        if (OperatingSystem.IsLinux() &&
            RuntimeInformation.OSArchitecture == Architecture.X64)
        {
            RunLinux();
            return;
        }

        throw new PlatformNotSupportedException(
            "FFmpeg video support requires win-x64 or linux-x64.");
    }

    private static void RunWindows()
    {
        string nativeSource = Path.Combine(
            AppContext.BaseDirectory, "ffmpeg", "runtimes", "win-x64", "native");
        Check(Directory.Exists(nativeSource), "RID-native test assets are present.");

        CheckManifestVerification(nativeSource);

        ExpectFfmpeg(CopyAndMutate(nativeSource, root => { }),
            "linux-x64", "unsupported RID");
        ExpectFfmpeg(CopyAndMutate(nativeSource, root =>
            File.Delete(Path.Combine(RidRoot(root), "FFMPEG-VENDOR-MANIFEST.json"))),
            "win-x64", "missing manifest");
        ExpectFfmpeg(CopyAndMutate(nativeSource, root =>
            File.AppendAllText(Path.Combine(RidRoot(root), "FFMPEG-VENDOR-MANIFEST.json"), " ")),
            "win-x64", "manifest bytes");
        ExpectFfmpeg(CopyAndMutate(nativeSource, root =>
            File.Copy(Path.Combine(RidRoot(root), "avutil-59.dll"),
                Path.Combine(RidRoot(root), "unexpected.dll"))),
            "win-x64", "extra module");
        ExpectFfmpeg(CopyAndMutate(nativeSource, root =>
            Directory.CreateDirectory(Path.Combine(RidRoot(root), "unexpected"))),
            "win-x64", "extra RID directory");

        foreach (string fileName in NativeFiles.Take(5))
        {
            ExpectFfmpeg(CopyAndMutate(nativeSource, root =>
                File.Delete(Path.Combine(RidRoot(root), fileName))),
                "win-x64", "missing " + fileName);
            ExpectFfmpeg(CopyAndMutate(nativeSource, root =>
            {
                string path = Path.Combine(RidRoot(root), fileName);
                using FileStream stream = File.Open(path, FileMode.Open, FileAccess.Write);
                stream.Position = 0;
                stream.WriteByte((byte)0x00);
            }),
                "win-x64", "hash " + fileName);
        }

        ExpectForeignModuleRejection(nativeSource);
        ExpectLockedModuleFailure(nativeSource);
        ExpectJunctionRejection(nativeSource);
        ExpectDirectoryChainSwapFailure(nativeSource);
        Check(!FfmpegNativeLibrary.IsShutdown &&
            FfmpegNativeLibrary.ActiveLifetimeCount == 0 &&
            FfmpegNativeLibrary.RetainedModuleCount == 0,
            "Pre-resolver failures remain retryable.");

        string validRoot = CopyAndMutate(nativeSource, _ => { });
        int moduleLoadedHookCount = 0;
        int moduleLoadingHookCount = 0;
        int nativeProbesHookCount = 0;
        string? shadowedDependencyPath = null;
        FfmpegNativeLifetime lifetime;
        FfmpegNativeLibrary.SetModuleLoadingTestHook((fileName, paths) =>
        {
            moduleLoadingHookCount++;
            if (fileName != "avformat-61.dll")
                return;

            (string dependencyName, string dependencyPath) =
                FindUnloadedAvFormatDependency();
            shadowedDependencyPath = Path.Combine(
                Path.GetDirectoryName(paths[fileName])!, dependencyName);
            File.Copy(dependencyPath, shadowedDependencyPath);
        });
        FfmpegNativeLibrary.SetModuleLoadedTestHook((_, paths) =>
        {
            moduleLoadedHookCount++;
            CheckFileLocksHeld(paths);
            CheckDirectoryLocksHeld(paths);
        });
        FfmpegNativeLibrary.SetNativeProbesTestHook(paths =>
        {
            nativeProbesHookCount++;
            CheckFileLocksHeld(paths);
            CheckDirectoryLocksHeld(paths);
        });
        try
        {
            lifetime = FfmpegNativeLibrary.Initialize(validRoot, "win-x64");
        }
        finally
        {
            FfmpegNativeLibrary.SetModuleLoadingTestHook(null);
            FfmpegNativeLibrary.SetModuleLoadedTestHook(null);
            FfmpegNativeLibrary.SetNativeProbesTestHook(null);
        }
        Check(moduleLoadingHookCount == 5 && moduleLoadedHookCount == 5 &&
                nativeProbesHookCount == 2,
            "All exact loads and native probe phases run while locks are observable.");
        Check(shadowedDependencyPath is not null && File.Exists(shadowedDependencyPath),
            "The load-boundary race fixture creates a package-local system DLL shadow.");
        Check(Process.GetCurrentProcess().Modules.Cast<ProcessModule>().All(module =>
                !string.Equals(module.FileName, shadowedDependencyPath,
                    StringComparison.OrdinalIgnoreCase)),
            "The system dependency shadow is never loaded from the package directory.");
        string validRidRoot = RidRoot(validRoot);
        Check(FfmpegNativeLibrary.LoadedPaths.Count == 5,
            "Exactly five modules load.");
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 1 &&
            FfmpegNativeLibrary.RetainedModuleCount == 5 &&
            FfmpegNativeLibrary.IsNetworkInitialized &&
            FfmpegNativeLibrary.NetworkInitializationCount == 1 &&
            FfmpegNativeLibrary.NetworkDeinitializationCount == 0,
            "First initialization acquires one lifetime and initializes networking once.");
        foreach (string path in FfmpegNativeLibrary.LoadedPaths)
        {
            Check(Path.IsPathFullyQualified(path) && IsContainedBy(path, validRidRoot),
                "Loaded module is contained by the exact RID root.");
            Check(HashMatchesManifest(path, validRidRoot),
                "Loaded module matches the manifest.");
        }
        Check(FfmpegNativeLibrary.LoadedPaths.SequenceEqual(
                FfmpegNativeLibrary.LoadedPaths.OrderBy(Path.GetFileName)),
            "Loaded module order is stable.");

        FfmpegNativeLifetime secondLifetime = FfmpegNativeLibrary.Initialize(
            validRoot, "win-x64", new FfmpegVideoOptions(), new FfmpegRtspOptions());
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 2 &&
            FfmpegNativeLibrary.NetworkInitializationCount == 1,
            "Same-root initialization increments the lease count without reinitializing.");

        ExpectFfmpeg(CopyAndMutate(nativeSource, _ => { }),
            "win-x64", "different package root after initialization");
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 2 &&
            FfmpegNativeLibrary.RetainedModuleCount == 5 &&
            FfmpegNativeLibrary.LoadedPaths.Count == 5 &&
            FfmpegNativeLibrary.IsNetworkInitialized &&
            !FfmpegNativeLibrary.IsShutdown,
            "A different-root failure preserves active loader state.");

        ExpectActiveResetRejection();

        using (var packet = AvPacketHandle.Allocate())
        using (var frame = AvFrameHandle.Allocate())
        {
            Check(!packet.IsInvalid && !frame.IsInvalid,
                "Native SafeHandles allocate while the lifetime is active.");
        }

        int formatReleaseCount = AvFormatContextHandle.SuccessfulReleaseCount;
        int packetReleaseCount = AvPacketHandle.SuccessfulReleaseCount;
        WeakReference<AvFormatContextHandle> abandonedFormatContext =
            CreateAbandonedFormatContext();
        WeakReference<AvPacketHandle> abandonedPacket = CreateAbandonedPacket();

        secondLifetime.Dispose();
        secondLifetime.Dispose();
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 1 &&
            FfmpegNativeLibrary.RetainedModuleCount == 5 &&
            FfmpegNativeLibrary.IsNetworkInitialized &&
            FfmpegNativeLibrary.NetworkDeinitializationCount == 0,
            "Disposing one idempotent lease retains active native state.");

        lifetime.Dispose();
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 0 &&
            FfmpegNativeLibrary.RetainedModuleCount == 5 &&
            FfmpegNativeLibrary.LoadedPaths.Count == 0 &&
            !FfmpegNativeLibrary.IsNetworkInitialized &&
            FfmpegNativeLibrary.NetworkInitializationCount == 1 &&
            FfmpegNativeLibrary.NetworkDeinitializationCount == 1 &&
            FfmpegNativeLibrary.IsShutdown,
            "Last lease disposal deinitializes networking and retains terminal modules.");

        FfmpegNativeLibrary.Shutdown();
        FfmpegNativeLibrary.Reset();
        Check(FfmpegNativeLibrary.IsShutdown &&
            FfmpegNativeLibrary.RetainedModuleCount == 5 &&
            FfmpegNativeLibrary.NetworkDeinitializationCount == 1,
            "Reset and shutdown remain idempotent without releasing modules.");

        ForceFinalizers();
        Check(!abandonedFormatContext.TryGetTarget(out _) &&
            !abandonedPacket.TryGetTarget(out _),
            "Abandoned SafeHandle reaches finalization after reset.");
        Check(AvFormatContextHandle.SuccessfulReleaseCount == formatReleaseCount + 1,
            "Uncached format-context cleanup resolves and succeeds after reset.");
        Check(AvPacketHandle.SuccessfulReleaseCount == packetReleaseCount + 1,
            "SafeHandle finalizer releases the native packet successfully.");
        Check(FfmpegNativeLibrary.RetainedModuleCount == 5,
            "Native modules remain retained after finalizer release.");
        ExpectFfmpeg(validRoot, "win-x64", "initialization after terminal shutdown");
    }

    private static void RunLinux()
    {
        const string rid = "linux-x64";
        string nativeSource = Path.Combine(
            AppContext.BaseDirectory, "ffmpeg", "runtimes", rid, "native");
        Check(Directory.Exists(nativeSource), "Linux x64 test assets are present.");

        ExpectFfmpeg(CopyAndMutateLinux(nativeSource, _ => { }),
            "win-x64", "cross-platform RID");
        ExpectFfmpeg(CopyAndMutateLinux(nativeSource, root =>
            File.Delete(Path.Combine(LinuxRidRoot(root), "FFMPEG-VENDOR-MANIFEST.json"))),
            rid, "missing Linux manifest");
        ExpectFfmpeg(CopyAndMutateLinux(nativeSource, root =>
            File.AppendAllText(Path.Combine(
                LinuxRidRoot(root), "FFMPEG-VENDOR-MANIFEST.json"), " ")),
            rid, "tampered Linux manifest");
        ExpectFfmpeg(CopyAndMutateLinux(nativeSource, root =>
            File.Copy(Path.Combine(LinuxRidRoot(root), "libavutil.so.59"),
                Path.Combine(LinuxRidRoot(root), "unexpected.so"))),
            rid, "extra Linux module");

        foreach (string fileName in LinuxNativeFiles.Take(5))
        {
            ExpectFfmpeg(CopyAndMutateLinux(nativeSource, root =>
                    File.Delete(Path.Combine(LinuxRidRoot(root), fileName))),
                rid, "missing " + fileName);
            ExpectFfmpeg(CopyAndMutateLinux(nativeSource, root =>
            {
                string path = Path.Combine(LinuxRidRoot(root), fileName);
                using FileStream stream = File.Open(path, FileMode.Open, FileAccess.Write);
                stream.Position = 0;
                stream.WriteByte(0);
            }), rid, "hash " + fileName);
        }

        Check(!FfmpegNativeLibrary.IsShutdown &&
            FfmpegNativeLibrary.ActiveLifetimeCount == 0 &&
            FfmpegNativeLibrary.RetainedModuleCount == 0,
            "Linux pre-load failures remain retryable.");

        string validRoot = CopyAndMutateLinux(nativeSource, _ => { });
        FfmpegNativeLifetime lifetime = FfmpegNativeLibrary.Initialize(validRoot, rid);
        FfmpegNativeLifetime secondLifetime = FfmpegNativeLibrary.Initialize(validRoot, rid);
        string validRidRoot = LinuxRidRoot(validRoot);
        Check(FfmpegNativeLibrary.LoadedPaths.Count == 5 &&
            FfmpegNativeLibrary.ActiveLifetimeCount == 2 &&
            FfmpegNativeLibrary.RetainedModuleCount == 5 &&
            FfmpegNativeLibrary.IsNetworkInitialized,
            "Linux initialization acquires one retained native graph and two leases.");
        foreach (string path in FfmpegNativeLibrary.LoadedPaths)
        {
            Check(Path.IsPathFullyQualified(path) &&
                    IsContainedBy(path, validRidRoot),
                "Linux loaded module is contained by the exact RID root.");
            Check(HashMatchesLinuxManifest(path, validRidRoot),
                "Linux loaded module matches the vendor manifest.");
        }
        Check(FfmpegNativeLibrary.LoadedPaths.SequenceEqual(
                FfmpegNativeLibrary.LoadedPaths.OrderBy(Path.GetFileName,
                    StringComparer.Ordinal)),
            "Linux loaded module order is stable.");

        ExpectFfmpeg(CopyAndMutateLinux(nativeSource, _ => { }),
            rid, "different Linux package root after initialization");
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 2 &&
            FfmpegNativeLibrary.RetainedModuleCount == 5 &&
            FfmpegNativeLibrary.IsNetworkInitialized &&
            !FfmpegNativeLibrary.IsShutdown,
            "A different Linux package root preserves active state.");

        using (var packet = AvPacketHandle.Allocate())
        using (var frame = AvFrameHandle.Allocate())
        {
            Check(!packet.IsInvalid && !frame.IsInvalid,
                "Linux SafeHandles allocate while the lifetime is active.");
        }

        secondLifetime.Dispose();
        secondLifetime.Dispose();
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 1 &&
            FfmpegNativeLibrary.NetworkDeinitializationCount == 0,
            "Linux idempotent lease disposal retains native state.");
        lifetime.Dispose();
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 0 &&
            FfmpegNativeLibrary.RetainedModuleCount == 5 &&
            FfmpegNativeLibrary.LoadedPaths.Count == 0 &&
            !FfmpegNativeLibrary.IsNetworkInitialized &&
            FfmpegNativeLibrary.NetworkInitializationCount == 1 &&
            FfmpegNativeLibrary.NetworkDeinitializationCount == 1 &&
            FfmpegNativeLibrary.IsShutdown,
            "Linux last-lease disposal reaches terminal shutdown once.");
        FfmpegNativeLibrary.Shutdown();
        FfmpegNativeLibrary.Reset();
        Check(FfmpegNativeLibrary.IsShutdown &&
            FfmpegNativeLibrary.RetainedModuleCount == 5,
            "Linux reset and shutdown retain loaded modules.");
        ExpectFfmpeg(validRoot, rid, "Linux initialization after terminal shutdown");
    }

    private static void CheckManifestVerification(string nativeSource)
    {
        string manifestPath = Path.Combine(nativeSource, "FFMPEG-VENDOR-MANIFEST.json");
        string lfText = Encoding.UTF8.GetString(
            FfmpegNativeLibrary.CanonicalizeManifestLineEndings(
                File.ReadAllBytes(manifestPath)));
        int firstLf = lfText.IndexOf('\n');
        Check(firstLf >= 0 && lfText.EndsWith("\n", StringComparison.Ordinal),
            "Vendor manifest has canonical LF text.");

        CheckManifestVerificationCase(
            nativeSource, Encoding.UTF8.GetBytes(lfText), true, "LF manifest");
        CheckManifestVerificationCase(
            nativeSource,
            Encoding.UTF8.GetBytes(lfText.Replace("\n", "\r\n", StringComparison.Ordinal)),
            true,
            "CRLF manifest");
        CheckManifestVerificationCase(
            nativeSource,
            Encoding.UTF8.GetBytes(lfText.Insert(firstLf, "\r")),
            false,
            "mixed-line-ending manifest");
        CheckManifestVerificationCase(
            nativeSource,
            Encoding.UTF8.GetBytes(lfText.Remove(firstLf, 1).Insert(firstLf, "\r")),
            false,
            "bare-CR manifest");
        CheckManifestVerificationCase(
            nativeSource,
            Encoding.UTF8.GetBytes(lfText[..firstLf]),
            false,
            "malformed manifest");

        string tampered = lfText.Replace(
            "\"schemaVersion\": 4", "\"schemaVersion\": 5", StringComparison.Ordinal);
        Check(tampered != lfText, "Vendor manifest tamper target is present.");
        CheckManifestVerificationCase(
            nativeSource,
            Encoding.UTF8.GetBytes(tampered),
            false,
            "tampered manifest");
    }

    private static void CheckManifestVerificationCase(
        string nativeSource,
        byte[] manifestBytes,
        bool expectedToValidate,
        string description)
    {
        bool manifestValidated = false;
        FfmpegNativeLibrary.SetManifestValidatedTestHook(_ =>
        {
            manifestValidated = true;
            throw new InvalidOperationException("stop after manifest validation");
        });
        FfmpegNativeLibrary.SetModuleLoadingTestHook((_, _) =>
            throw new InvalidOperationException("manifest validation seam was not reached"));
        try
        {
            ExpectFfmpeg(
                CopyAndMutate(nativeSource, root => File.WriteAllBytes(
                    Path.Combine(RidRoot(root), "FFMPEG-VENDOR-MANIFEST.json"),
                    manifestBytes)),
                "win-x64",
                description);
        }
        finally
        {
            FfmpegNativeLibrary.SetManifestValidatedTestHook(null);
            FfmpegNativeLibrary.SetModuleLoadingTestHook(null);
        }

        Check(manifestValidated == expectedToValidate,
            description + (expectedToValidate
                ? " reaches production manifest validation."
                : " is rejected before production manifest validation completes."));
        Check(!FfmpegNativeLibrary.IsShutdown &&
            FfmpegNativeLibrary.ActiveLifetimeCount == 0 &&
            FfmpegNativeLibrary.RetainedModuleCount == 0,
            description + " leaves the loader retryable.");
    }

    private static void ExpectForeignModuleRejection(string nativeSource)
    {
        string foreignRoot = Path.Combine(
            Path.GetTempPath(), "maomi-foreign-ffmpeg-" + Guid.NewGuid().ToString("N"));
        string foreignPath = Path.Combine(foreignRoot, "avutil-59.dll");
        Directory.CreateDirectory(foreignRoot);
        File.Copy(Path.Combine(nativeSource, "avutil-59.dll"), foreignPath);
        nint foreignHandle = 0;
        try
        {
            foreignHandle = NativeLibrary.Load(foreignPath);
            Check(foreignHandle != 0, "Foreign test module preloads.");
            ExpectFfmpeg(CopyAndMutate(nativeSource, _ => { }),
                "win-x64", "foreign admitted module");
            Check(FfmpegNativeLibrary.RetainedModuleCount == 0 &&
                FfmpegNativeLibrary.LoadedPaths.Count == 0 &&
                !FfmpegNativeLibrary.IsShutdown,
                "Foreign-module rejection happens before exact loading.");
        }
        finally
        {
            if (foreignHandle != 0)
                NativeLibrary.Free(foreignHandle);
            TryDelete(foreignRoot);
        }
    }

    private static void ExpectLockedModuleFailure(string nativeSource)
    {
        bool hookCalled = false;
        bool writesBlocked = true;
        bool replacementsBlocked = true;
        FfmpegNativeLibrary.SetPreLoadTestHook(paths =>
        {
            hookCalled = true;
            foreach (string fileName in NativeFiles)
            {
                string path = paths[fileName];
                writesBlocked &= IsWriteBlocked(path);
                replacementsBlocked &= IsReplacementBlocked(path);
            }
            CheckDirectoryLocksHeld(paths);

            throw new InvalidOperationException("stop after lock contract probe");
        });
        try
        {
            ExpectFfmpeg(CopyAndMutate(nativeSource, _ => { }),
                "win-x64", "locked pre-load failure");
        }
        finally
        {
            FfmpegNativeLibrary.SetPreLoadTestHook(null);
        }

        Check(hookCalled && writesBlocked && replacementsBlocked,
            "Read-only file shares block writes and replacement for every admitted file.");
        Check(FfmpegNativeLibrary.RetainedModuleCount == 0 &&
            FfmpegNativeLibrary.LoadedPaths.Count == 0 &&
            !FfmpegNativeLibrary.IsShutdown,
            "Locked pre-load failure remains retryable without native loads.");
    }

    private static void ExpectJunctionRejection(string nativeSource)
    {
        ExpectFfmpeg(CopyAndMutate(nativeSource, root =>
            {
                string runtimes = Path.Combine(root, "runtimes");
                string parked = Path.Combine(root, "runtimes-real");
                Directory.Move(runtimes, parked);
                CreateJunction(runtimes, parked);
            }),
            "win-x64", "pre-existing directory junction");
    }

    private static void ExpectDirectoryChainSwapFailure(string nativeSource)
    {
        string container = Path.Combine(
            Path.GetTempPath(), "maomi-{{SECRET_1c3k7jme}}" + Guid.NewGuid().ToString("N"));
        string packageRoot = Path.Combine(container, "package");
        string alternateRoot = Path.Combine(container, "alternate");
        CopyPackage(nativeSource, packageRoot);
        CopyPackage(nativeSource, alternateRoot);

        string packageJunction = Path.Combine(container, "package-junction");
        string containerJunction = container + "-junction";
        string runtimesJunction = Path.Combine(packageRoot, "runtimes-junction");
        string ridJunction = Path.Combine(packageRoot, "runtimes", "rid-junction");
        string nativeJunction = Path.Combine(
            packageRoot, "runtimes", "win-x64", "native-junction");
        CreateJunction(packageJunction, alternateRoot);
        CreateJunction(containerJunction, alternateRoot);
        CreateJunction(runtimesJunction, Path.Combine(alternateRoot, "runtimes"));
        CreateJunction(ridJunction,
            Path.Combine(alternateRoot, "runtimes", "win-x64"));
        CreateJunction(nativeJunction, RidRoot(alternateRoot));

        string[] originals =
        [
            container,
            packageRoot,
            Path.Combine(packageRoot, "runtimes"),
            Path.Combine(packageRoot, "runtimes", "win-x64"),
            RidRoot(packageRoot),
        ];
        string[] stagedJunctions =
        [
            containerJunction,
            packageJunction,
            runtimesJunction,
            ridJunction,
            nativeJunction,
        ];
        bool hookCalled = false;
        bool allMovesBlocked = true;
        bool anyAliasInstalled = false;
        var blockedMoves = new bool[originals.Length];
        FfmpegNativeLibrary.SetDirectoryLockedTestHook(ridRoot =>
        {
            hookCalled = true;
            CheckFileLocksHeld(NativeFiles.ToDictionary(
                fileName => fileName,
                fileName => Path.Combine(ridRoot, fileName),
                StringComparer.Ordinal));
            for (int index = 0; index < originals.Length; index++)
            {
                DirectorySwapResult result = TryJunctionSwap(
                    originals[index],
                    stagedJunctions[index],
                    originals[index] + "-parked");
                blockedMoves[index] = result.MoveBlocked;
                allMovesBlocked &= result.MoveBlocked;
                anyAliasInstalled |= result.AliasInstalled;
            }

            CheckDirectoryLocksHeld(ridRoot);
            throw new InvalidOperationException("stop after directory swap probe");
        });
        try
        {
            ExpectFfmpeg(packageRoot, "win-x64", "locked directory-chain swap");
            Check(hookCalled && allMovesBlocked && !anyAliasInstalled,
                "Every ancestor and RID directory blocks a junction swap before loading: " +
                string.Join(",", blockedMoves));
            Check(FfmpegNativeLibrary.RetainedModuleCount == 0 &&
                FfmpegNativeLibrary.LoadedPaths.Count == 0 &&
                !FfmpegNativeLibrary.IsShutdown,
                "Blocked directory swap failure remains redacted and retryable.");
        }
        finally
        {
            FfmpegNativeLibrary.SetDirectoryLockedTestHook(null);
            TryDeleteJunction(containerJunction);
            TryDelete(container);
        }
    }

    private static DirectorySwapResult TryJunctionSwap(
        string original,
        string stagedJunction,
        string parked)
    {
        bool moved = false;
        bool aliasInstalled = false;
        try
        {
            Directory.Move(original, parked);
            moved = true;
            try
            {
                Directory.Move(stagedJunction, original);
                aliasInstalled = true;
            }
            catch (IOException)
            {
            }
            catch (UnauthorizedAccessException)
            {
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
        finally
        {
            if (moved)
            {
                if (aliasInstalled)
                    Directory.Delete(original, recursive: false);
                Directory.Move(parked, original);
            }
        }

        return new DirectorySwapResult(!moved, aliasInstalled);
    }

    private static bool IsWriteBlocked(string path)
    {
        try
        {
            using FileStream stream = new(
                path, FileMode.Open, FileAccess.Write, FileShare.ReadWrite);
        }
        catch (IOException)
        {
            return true;
        }
        catch (UnauthorizedAccessException)
        {
            return true;
        }

        return false;
    }

    private static bool IsReplacementBlocked(string path)
    {
        string movedPath = path + ".replacement";
        try
        {
            File.Move(path, movedPath);
            return false;
        }
        catch (IOException)
        {
            return true;
        }
        catch (UnauthorizedAccessException)
        {
            return true;
        }
        finally
        {
            if (File.Exists(movedPath) && !File.Exists(path))
                File.Move(movedPath, path);
        }
    }

    private static (string DependencyName, string DependencyPath)
        FindUnloadedAvFormatDependency()
    {
        var loadedNames = Process.GetCurrentProcess().Modules
            .Cast<ProcessModule>()
            .Select(module => module.ModuleName)
            .ToHashSet(StringComparer.OrdinalIgnoreCase);
        string[] candidates =
        [
            "SHELL32.dll",
            "GDI32.dll",
            "Secur32.dll",
            "IPHLPAPI.DLL",
            "CRYPT32.dll",
            "WS2_32.dll",
        ];
        foreach (string candidate in candidates)
        {
            string path = Path.Combine(Environment.SystemDirectory, candidate);
            if (!loadedNames.Contains(candidate) && File.Exists(path))
                return (candidate, path);
        }

        throw new InvalidOperationException(
            "No unloaded avformat system dependency is available for the search-isolation race test.");
    }

    private static void CheckFileLocksHeld(
        IReadOnlyDictionary<string, string> paths)
    {
        foreach (string fileName in NativeFiles)
            Check(IsWriteBlocked(paths[fileName]) && IsReplacementBlocked(paths[fileName]),
                "File lock remains held for " + fileName + ".");
    }

    private static void CheckDirectoryLocksHeld(
        IReadOnlyDictionary<string, string> paths)
    {
        string nativeRoot = Path.GetDirectoryName(paths[NativeFiles[^1]])!;
        CheckDirectoryLocksHeld(nativeRoot);
    }

    private static void CheckDirectoryLocksHeld(string nativeRoot)
    {
        string ridRoot = Directory.GetParent(nativeRoot)!.FullName;
        string runtimesRoot = Directory.GetParent(ridRoot)!.FullName;
        string packageRoot = Directory.GetParent(runtimesRoot)!.FullName;
        foreach (string directory in new[]
                 {
                     packageRoot,
                     runtimesRoot,
                     ridRoot,
                     nativeRoot,
                 })
        {
            Check(IsDirectoryReplacementBlocked(directory),
                "Directory lock blocks replacement in " + directory + ".");
        }
    }

    private static bool IsDirectoryReplacementBlocked(string directory)
    {
        string movedPath = directory + "-lock-probe-" + Guid.NewGuid().ToString("N");
        try
        {
            Directory.Move(directory, movedPath);
            return false;
        }
        catch (IOException)
        {
            return true;
        }
        catch (UnauthorizedAccessException)
        {
            return true;
        }
        finally
        {
            if (Directory.Exists(movedPath) && !Directory.Exists(directory))
                Directory.Move(movedPath, directory);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference<AvFormatContextHandle> CreateAbandonedFormatContext()
    {
        var context = AvFormatContextHandle.Allocate();
        return new WeakReference<AvFormatContextHandle>(context);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static WeakReference<AvPacketHandle> CreateAbandonedPacket()
    {
        var packet = AvPacketHandle.Allocate();
        return new WeakReference<AvPacketHandle>(packet);
    }

    private static void ForceFinalizers()
    {
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
        GC.WaitForPendingFinalizers();
        GC.Collect(2, GCCollectionMode.Forced, blocking: true, compacting: true);
    }

    private static void ExpectActiveResetRejection()
    {
        try
        {
            FfmpegNativeLibrary.Reset();
        }
        catch (FfmpegVideoException error)
        {
            Check(error.Error == YoloVideoSourceError.AbiMismatch &&
                !error.IsRetryable && error.NativeStatus == 0 &&
                error.InnerException is null && error.Data.Count == 0,
                "Reset with active lifetimes is redacted AbiMismatch/false.");
            return;
        }

        throw new InvalidOperationException("Reset unexpectedly succeeded with active lifetimes.");
    }

    private static string CopyAndMutate(
        string nativeSource,
        Action<string> mutate)
    {
        string packageRoot = Path.Combine(
            Path.GetTempPath(), "maomi-ffmpeg-abi-" + Guid.NewGuid().ToString("N"));
        CopyPackage(nativeSource, packageRoot);
        mutate(packageRoot);
        return packageRoot;
    }

    private static string CopyAndMutateLinux(
        string nativeSource,
        Action<string> mutate)
    {
        string packageRoot = Path.Combine(
            Path.GetTempPath(), "maomi-linux-ffmpeg-" + Guid.NewGuid().ToString("N"));
        CopyLinuxPackage(nativeSource, packageRoot);
        mutate(packageRoot);
        return packageRoot;
    }

    private static void CopyPackage(string nativeSource, string packageRoot)
    {
        string destination = RidRoot(packageRoot);
        Directory.CreateDirectory(destination);
        foreach (string fileName in NativeFiles)
            File.Copy(Path.Combine(nativeSource, fileName), Path.Combine(destination, fileName));
    }

    private static void CopyLinuxPackage(string nativeSource, string packageRoot)
    {
        string destination = LinuxRidRoot(packageRoot);
        Directory.CreateDirectory(destination);
        foreach (string fileName in LinuxNativeFiles)
            File.Copy(Path.Combine(nativeSource, fileName), Path.Combine(destination, fileName));
    }

    private static void CreateJunction(string path, string target)
    {
        var startInfo = new ProcessStartInfo("cmd.exe")
        {
            CreateNoWindow = true,
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            Arguments = "/d /c mklink /J \"" + path + "\" \"" + target + "\"",
        };
        using Process process = Process.Start(startInfo) ??
            throw new InvalidOperationException("Could not start cmd.exe for junction creation.");
        string standardOutput = process.StandardOutput.ReadToEnd();
        string standardError = process.StandardError.ReadToEnd();
        process.WaitForExit();
        Check(process.ExitCode == 0 && Directory.Exists(path),
            "Windows junction fixture can be created without elevation: " +
            process.ExitCode + "; " + standardOutput + standardError);
    }

    private static void ExpectFfmpeg(string packageRoot, string rid, string description)
    {
        try
        {
            try
            {
                FfmpegNativeLibrary.Initialize(packageRoot, rid);
            }
            catch (FfmpegVideoException error)
            {
                Check(error.Error == YoloVideoSourceError.AbiMismatch &&
                    !error.IsRetryable && error.NativeStatus == 0 &&
                    error.InnerException is null && error.Data.Count == 0,
                    description + " is redacted AbiMismatch/false.");
                Check(error.Message ==
                        "FFmpeg video source error: AbiMismatch; nativeStatus=0; retryable=False.",
                    description + " has the stable redacted message.");
                Check(!error.Message.Contains(packageRoot, StringComparison.OrdinalIgnoreCase) &&
                    !error.Message.Contains("user:", StringComparison.OrdinalIgnoreCase) &&
                    !error.Message.Contains("password", StringComparison.OrdinalIgnoreCase) &&
                    !error.Message.Contains("query", StringComparison.OrdinalIgnoreCase),
                    description + " does not disclose package or secret fields.");
                return;
            }
            catch (Exception error)
            {
                throw new InvalidOperationException(
                    description + " returned the wrong exception type: " + error.GetType().Name,
                    error);
            }

            throw new InvalidOperationException(description + " unexpectedly initialized.");
        }
        finally
        {
            TryDelete(packageRoot);
        }
    }

    private static void TryDelete(string packageRoot)
    {
        try
        {
            if (Directory.Exists(packageRoot))
                Directory.Delete(packageRoot, recursive: true);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    private static void TryDeleteJunction(string path)
    {
        try
        {
            if (Directory.Exists(path))
                Directory.Delete(path, recursive: false);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    private static bool HashMatchesManifest(string path, string ridRoot)
    {
        string manifestPath = Path.Combine(ridRoot, "FFMPEG-VENDOR-MANIFEST.json");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(manifestPath));
        string fileName = Path.GetFileName(path);
        JsonElement file = document.RootElement.GetProperty("files").EnumerateArray()
            .Single(item => item.GetProperty("path").GetString() == fileName);
        string expected = file.GetProperty("sha256").GetString()!;
        return Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))) == expected &&
            new FileInfo(path).Length == file.GetProperty("length").GetInt64();
    }

    private static bool HashMatchesLinuxManifest(string path, string ridRoot)
    {
        string manifestPath = Path.Combine(ridRoot, "FFMPEG-VENDOR-MANIFEST.json");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllBytes(manifestPath));
        string fileName = Path.GetFileName(path);
        JsonElement file = document.RootElement.GetProperty("libraries").EnumerateArray()
            .Single(item => item.GetProperty("fileName").GetString() == fileName);
        string expected = file.GetProperty("sha256").GetString()!;
        return Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))) == expected &&
            new FileInfo(path).Length == file.GetProperty("length").GetInt64();
    }

    private static string RidRoot(string packageRoot) => Path.Combine(
        packageRoot, "runtimes", "win-x64", "native");

    private static string LinuxRidRoot(string packageRoot) => Path.Combine(
        packageRoot, "runtimes", "linux-x64", "native");

    private static bool IsContainedBy(string path, string directory)
    {
        string fullPath = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
        string fullDirectory = Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory));
        return fullPath.StartsWith(
            fullDirectory + Path.DirectorySeparatorChar,
            OperatingSystem.IsWindows()
                ? StringComparison.OrdinalIgnoreCase
                : StringComparison.Ordinal);
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }

    private readonly record struct DirectorySwapResult(
        bool MoveBlocked,
        bool AliasInstalled);
}
