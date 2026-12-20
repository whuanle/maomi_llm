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

        string validRoot = CopyAndMutate(nativeSource, _ => { });
        FfmpegNativeLibrary.Initialize(validRoot, "win-x64");
        string validRidRoot = RidRoot(validRoot);
        Check(FfmpegNativeLibrary.LoadedPaths.Count == 5,
            "Exactly five modules load.");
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

        ExpectFfmpeg(CopyAndMutate(nativeSource, _ => { }),
            "win-x64", "different package root after initialization");
        FfmpegNativeLibrary.Initialize(validRoot, "win-x64");
        using (var packet = AvPacketHandle.Allocate())
        using (var frame = AvFrameHandle.Allocate())
        {
            Check(!packet.IsInvalid && !frame.IsInvalid,
                "Failed repeat initialization preserves native resolution.");
        }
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
