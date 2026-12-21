using System.Runtime.ExceptionServices;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

namespace Maomi.LLM.Runtime.Models.Vision.Yolo;

public static class YoloMediaModelExtensions
{
    public static IAsyncEnumerable<YoloVideoEvent> DetectVideoFileAsync(
        this YoloModel model,
        string path,
        FfmpegVideoOptions? ffmpegOptions = null,
        YoloVideoOptions? videoOptions = null,
        CancellationToken cancellationToken = default) =>
        DetectVideoFileAsync(
            model,
            path,
            ffmpegOptions,
            videoOptions,
            cancellationToken,
            YoloMediaFactory.Instance,
            NoOpYoloMediaObserver.Instance);

    public static IAsyncEnumerable<YoloVideoEvent> DetectRtspAsync(
        this YoloModel model,
        Uri uri,
        FfmpegRtspOptions? ffmpegOptions = null,
        YoloVideoOptions? videoOptions = null,
        CancellationToken cancellationToken = default) =>
        DetectRtspAsync(
            model,
            uri,
            ffmpegOptions,
            videoOptions,
            cancellationToken,
            YoloMediaFactory.Instance,
            NoOpYoloMediaObserver.Instance);

    internal static IAsyncEnumerable<YoloVideoEvent> DetectVideoFileAsync(
        YoloModel model,
        string path,
        FfmpegVideoOptions? ffmpegOptions,
        YoloVideoOptions? videoOptions,
        CancellationToken cancellationToken,
        IYoloMediaFactory factory,
        IYoloMediaObserver observer) =>
        ProcessAsync(
            model,
            token => factory.OpenFileAsync(path, ffmpegOptions, token),
            videoOptions,
            YoloVideoMode.Offline,
            factory,
            observer,
            cancellationToken);

    internal static IAsyncEnumerable<YoloVideoEvent> DetectRtspAsync(
        YoloModel model,
        Uri uri,
        FfmpegRtspOptions? ffmpegOptions,
        YoloVideoOptions? videoOptions,
        CancellationToken cancellationToken,
        IYoloMediaFactory factory,
        IYoloMediaObserver observer) =>
        ProcessAsync(
            model,
            token => factory.ConnectRtspAsync(uri, ffmpegOptions, token),
            videoOptions,
            YoloVideoMode.Live,
            factory,
            observer,
            cancellationToken);

    private static async IAsyncEnumerable<YoloVideoEvent> ProcessAsync(
        YoloModel model,
        Func<CancellationToken, ValueTask<IYoloVideoSource>> openSourceAsync,
        YoloVideoOptions? videoOptions,
        YoloVideoMode mode,
        IYoloMediaFactory factory,
        IYoloMediaObserver observer,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(openSourceAsync);
        ArgumentNullException.ThrowIfNull(factory);
        ArgumentNullException.ThrowIfNull(observer);
        cancellationToken.ThrowIfCancellationRequested();

        YoloVideoOptions normalizedOptions =
            (videoOptions ?? new YoloVideoOptions()) with { Mode = mode };
        observer.VideoOptionsNormalized(normalizedOptions);

        IYoloVideoSource? source = null;
        IYoloMediaSession? session = null;
        IAsyncEnumerator<YoloVideoEvent>? iterator = null;
        Exception? processingFailure = null;
        try
        {
            try
            {
                source = await openSourceAsync(cancellationToken).ConfigureAwait(false);
            }
            catch (Exception error)
            {
                processingFailure = error;
                throw;
            }

            try
            {
                session = factory.CreateSession(model);
            }
            catch (Exception error)
            {
                processingFailure = error;
                throw;
            }

            try
            {
                iterator = session.ProcessAsync(
                        source,
                        normalizedOptions,
                        cancellationToken)
                    .GetAsyncEnumerator(cancellationToken);
            }
            catch (Exception error)
            {
                processingFailure = error;
                throw;
            }

            while (true)
            {
                YoloVideoEvent? current;
                bool moved;
                try
                {
                    moved = await iterator.MoveNextAsync().ConfigureAwait(false);
                    current = moved ? iterator.Current : null;
                }
                catch (Exception error)
                {
                    processingFailure = error;
                    throw;
                }
                if (!moved)
                    break;
                yield return current!;
            }
        }
        finally
        {
            List<Exception>? cleanupFailures = null;
            if (iterator is not null)
            {
                try
                {
                    observer.Disposing(YoloMediaResource.Iterator);
                }
                catch (Exception error)
                {
                    AddFailure(ref cleanupFailures, error);
                }
                try
                {
                    await iterator.DisposeAsync().ConfigureAwait(false);
                }
                catch (Exception error)
                {
                    AddFailure(ref cleanupFailures, error);
                }
            }

            if (session is not null)
            {
                try
                {
                    observer.Disposing(YoloMediaResource.VideoSession);
                }
                catch (Exception error)
                {
                    AddFailure(ref cleanupFailures, error);
                }
                try
                {
                    await session.DisposeAsync().ConfigureAwait(false);
                }
                catch (Exception error)
                {
                    AddFailure(ref cleanupFailures, error);
                }
            }

            if (source is not null)
            {
                try
                {
                    observer.Disposing(YoloMediaResource.Source);
                }
                catch (Exception error)
                {
                    AddFailure(ref cleanupFailures, error);
                }
                try
                {
                    await source.DisposeAsync().ConfigureAwait(false);
                }
                catch (Exception error)
                {
                    AddFailure(ref cleanupFailures, error);
                }
            }

            ThrowCleanupFailures(processingFailure, cleanupFailures);
        }
    }

    private static void AddFailure(ref List<Exception>? failures, Exception error)
    {
        failures ??= [];
        failures.Add(error);
    }

    private static void ThrowCleanupFailures(
        Exception? processingFailure,
        List<Exception>? cleanupFailures)
    {
        if (cleanupFailures is null)
            return;

        if (processingFailure is not null)
        {
            cleanupFailures.Insert(0, processingFailure);
            throw new AggregateException(
                "YOLO media processing and cleanup both failed.", cleanupFailures);
        }

        if (cleanupFailures.Count == 1)
            ExceptionDispatchInfo.Capture(cleanupFailures[0]).Throw();

        throw new AggregateException("YOLO media cleanup failed.", cleanupFailures);
    }
}

internal interface IYoloMediaFactory
{
    ValueTask<IYoloVideoSource> OpenFileAsync(
        string path,
        FfmpegVideoOptions? options,
        CancellationToken cancellationToken);

    ValueTask<IYoloVideoSource> ConnectRtspAsync(
        Uri uri,
        FfmpegRtspOptions? options,
        CancellationToken cancellationToken);

    IYoloMediaSession CreateSession(YoloModel model);
}

internal interface IYoloMediaSession : IAsyncDisposable
{
    IAsyncEnumerable<YoloVideoEvent> ProcessAsync(
        IYoloVideoSource source,
        YoloVideoOptions options,
        CancellationToken cancellationToken);
}

internal interface IYoloMediaObserver
{
    void VideoOptionsNormalized(YoloVideoOptions options);
    void Disposing(YoloMediaResource resource);
}

internal enum YoloMediaResource
{
    Iterator,
    VideoSession,
    Source,
}

internal sealed class YoloMediaFactory : IYoloMediaFactory
{
    private const string ManifestFileName = "FFMPEG-VENDOR-MANIFEST.json";
    private static readonly Lazy<FfmpegNativeLifetime> NativeLifetime = new(
        InitializeNativeLifetime,
        LazyThreadSafetyMode.ExecutionAndPublication);

    internal static YoloMediaFactory Instance { get; } = new();

    public async ValueTask<IYoloVideoSource> OpenFileAsync(
        string path,
        FfmpegVideoOptions? options,
        CancellationToken cancellationToken)
    {
        _ = NativeLifetime.Value;
        return await FfmpegVideoSource.OpenFileAsync(path, options, cancellationToken)
            .ConfigureAwait(false);
    }

    public async ValueTask<IYoloVideoSource> ConnectRtspAsync(
        Uri uri,
        FfmpegRtspOptions? options,
        CancellationToken cancellationToken)
    {
        _ = NativeLifetime.Value;
        return await FfmpegVideoSource.ConnectRtspAsync(uri, options, cancellationToken)
            .ConfigureAwait(false);
    }

    public IYoloMediaSession CreateSession(YoloModel model) =>
        new YoloMediaSession(model);

    private static FfmpegNativeLifetime InitializeNativeLifetime()
    {
        string requiredRid = GetRequiredRid();
        foreach (string packageRoot in EnumeratePackageRoots())
        {
            string manifest = Path.Combine(
                packageRoot,
                "runtimes",
                requiredRid,
                "native",
                ManifestFileName);
            if (File.Exists(manifest))
                return FfmpegNativeLibrary.Initialize(packageRoot, requiredRid);
        }
        throw FfmpegErrors.AbiMismatch();
    }

    private static string GetRequiredRid()
    {
        if (RuntimeInformation.OSArchitecture != Architecture.X64)
            throw FfmpegErrors.AbiMismatch();

        if (OperatingSystem.IsWindows())
            return "win-x64";
        if (OperatingSystem.IsLinux())
            return "linux-x64";

        throw FfmpegErrors.AbiMismatch();
    }

    private static IEnumerable<string> EnumeratePackageRoots()
    {
        string? loadedRoot = GetLoadedPackageRoot();
        if (loadedRoot is not null)
            yield return loadedRoot;

        string baseDirectory = Path.TrimEndingDirectorySeparator(AppContext.BaseDirectory);
        yield return baseDirectory;

        string projectTestRoot = Path.Combine(baseDirectory, "ffmpeg");
        if (!projectTestRoot.Equals(baseDirectory, StringComparison.Ordinal))
            yield return projectTestRoot;
    }

    private static string? GetLoadedPackageRoot()
    {
        string? loadedPath = FfmpegNativeLibrary.LoadedPaths.FirstOrDefault();
        if (loadedPath is null)
            return null;

        string requiredRid = GetRequiredRid();
        DirectoryInfo? native = Directory.GetParent(loadedPath);
        DirectoryInfo? rid = native?.Parent;
        DirectoryInfo? runtimes = rid?.Parent;
        DirectoryInfo? package = runtimes?.Parent;
        return native is not null && rid is not null && runtimes is not null &&
            package is not null &&
            native.Name.Equals("native", StringComparison.Ordinal) &&
            rid.Name.Equals(requiredRid, StringComparison.Ordinal) &&
            runtimes.Name.Equals("runtimes", StringComparison.Ordinal)
                ? package.FullName
                : null;
    }
}

internal sealed class YoloMediaSession : IYoloMediaSession
{
    private readonly YoloVideoSession _session;

    internal YoloMediaSession(YoloModel model)
    {
        _session = YoloVideoSession.Create(model);
    }

    public IAsyncEnumerable<YoloVideoEvent> ProcessAsync(
        IYoloVideoSource source,
        YoloVideoOptions options,
        CancellationToken cancellationToken) =>
        _session.ProcessAsync(source, options, cancellationToken);

    public ValueTask DisposeAsync() => _session.DisposeAsync();
}

internal sealed class NoOpYoloMediaObserver : IYoloMediaObserver
{
    internal static NoOpYoloMediaObserver Instance { get; } = new();

    public void VideoOptionsNormalized(YoloVideoOptions options)
    {
    }

    public void Disposing(YoloMediaResource resource)
    {
    }
}
