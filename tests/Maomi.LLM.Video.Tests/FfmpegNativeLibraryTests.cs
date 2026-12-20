using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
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

    public static void Run()
    {
        string nativeSource = Path.Combine(
            AppContext.BaseDirectory, "runtimes", "win-x64", "native");
        Check(Directory.Exists(nativeSource), "RID-native test assets are present.");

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
        Check(!FfmpegNativeLibrary.IsShutdown &&
            FfmpegNativeLibrary.ActiveLifetimeCount == 0 &&
            FfmpegNativeLibrary.RetainedModuleCount == 0,
            "Pre-resolver failures remain retryable.");

        string validRoot = CopyAndMutate(nativeSource, _ => { });
        int moduleLoadedHookCount = 0;
        int nativeProbesHookCount = 0;
        FfmpegNativeLifetime lifetime;
        FfmpegNativeLibrary.SetModuleLoadedTestHook((_, paths) =>
        {
            moduleLoadedHookCount++;
            CheckModuleLocksHeld(paths);
        });
        FfmpegNativeLibrary.SetNativeProbesTestHook(paths =>
        {
            nativeProbesHookCount++;
            CheckModuleLocksHeld(paths);
        });
        try
        {
            lifetime = FfmpegNativeLibrary.Initialize(validRoot, "win-x64");
        }
        finally
        {
            FfmpegNativeLibrary.SetModuleLoadedTestHook(null);
            FfmpegNativeLibrary.SetNativeProbesTestHook(null);
        }
        Check(moduleLoadedHookCount == 5 && nativeProbesHookCount == 2,
            "All exact loads and native probe phases run while locks are observable.");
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
            foreach (string fileName in NativeFiles.Take(5))
            {
                string path = paths[fileName];
                writesBlocked &= IsWriteBlocked(path);
                replacementsBlocked &= IsReplacementBlocked(path);
            }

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
            "Read-only file shares block writes and replacement for every admitted module.");
        Check(FfmpegNativeLibrary.RetainedModuleCount == 0 &&
            FfmpegNativeLibrary.LoadedPaths.Count == 0 &&
            !FfmpegNativeLibrary.IsShutdown,
            "Locked pre-load failure remains retryable without native loads.");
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

    private static void CheckModuleLocksHeld(
        IReadOnlyDictionary<string, string> paths)
    {
        foreach (string fileName in NativeFiles.Take(5))
            Check(IsWriteBlocked(paths[fileName]) && IsReplacementBlocked(paths[fileName]),
                "Module lock remains held for " + fileName + ".");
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
        string destination = RidRoot(packageRoot);
        Directory.CreateDirectory(destination);
        foreach (string fileName in NativeFiles)
            File.Copy(Path.Combine(nativeSource, fileName), Path.Combine(destination, fileName));
        mutate(packageRoot);
        return packageRoot;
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

    private static string RidRoot(string packageRoot) => Path.Combine(
        packageRoot, "runtimes", "win-x64", "native");

    private static bool IsContainedBy(string path, string directory)
    {
        string fullPath = Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));
        string fullDirectory = Path.TrimEndingDirectorySeparator(Path.GetFullPath(directory));
        return fullPath.StartsWith(
            fullDirectory + Path.DirectorySeparatorChar,
            StringComparison.OrdinalIgnoreCase);
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }
}
