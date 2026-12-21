using System.Reflection;
using System.Runtime.CompilerServices;
using System.Xml.Linq;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using Maomi.LLM.Runtime.Vision.Video.FFmpeg.Interop;

internal static class YoloMediaConvenienceTests
{
    private static readonly YoloVideoEvent[] ExpectedEvents = CreateExpectedEvents();

    internal static async Task RunAsync(string modelDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelDirectory);
        VerifyPublicApi();
        VerifyProjectGraph();

        using YoloModel model = YoloRuntime.Load(modelDirectory);
        await VerifyFileAndOptionsAsync(model);
        await VerifyRtspAndOptionsAsync(model);
        await VerifyFaultAsync(model);
        await VerifyCancellationAsync(model);
        await VerifyBreakAsync(model);
        await VerifyManualDisposalAsync(model);
        await VerifyPartialAcquisitionAsync(model);
        await VerifyCleanupFailureAsync(model);
        await VerifyPublicFilePathAsync(model);

        var finalTrace = new TestTrace();
        var finalFactory = new TestFactory(ExpectedEvents, finalTrace);
        var finalObserver = new TestObserver();
        List<YoloVideoEvent> observed = await CollectAsync(
            YoloMediaModelExtensions.DetectVideoFileAsync(
                model,
                "recording.mp4",
                new FfmpegVideoOptions(),
                new YoloVideoOptions(),
                CancellationToken.None,
                finalFactory,
                finalObserver));
        Check(observed.SequenceEqual(ExpectedEvents),
            "The convenience iterator forwards the exact event instances in order.");
        Check(finalTrace.Disposals.SequenceEqual(
                new[] { "iterator", "video session", "source" }),
            "EOF cleanup is iterator, video session, source.");
        Check(model.HasInferenceForTest,
            "The convenience layer never disposes the caller-owned model.");
        model.Dispose();
        finalTrace.Disposals.Add("model");
        Check(finalTrace.Disposals.SequenceEqual(
                new[] { "iterator", "video session", "source", "model" }),
            "The model remains caller-owned and is disposed last.");

        Console.WriteLine("PASS Yolo.Media convenience and teardown.");
    }

    private static async Task VerifyFileAndOptionsAsync(YoloModel model)
    {
        var trace = new TestTrace();
        var factory = new TestFactory(ExpectedEvents, trace);
        var observer = new TestObserver();
        var decoder = new FfmpegVideoOptions { DecoderThreads = 3 };
        var callerOptions = new YoloVideoOptions
        {
            Mode = YoloVideoMode.Live,
            TargetFramesPerSecond = 12,
            MaximumQueuedFrames = 2,
        };

        IAsyncEnumerable<YoloVideoEvent> stream =
            YoloMediaModelExtensions.DetectVideoFileAsync(
                model,
                "capture.mp4",
                decoder,
                callerOptions,
                CancellationToken.None,
                factory,
                observer);
        Check(factory.OpenFileCalls == 0 && observer.NormalizedOptions is null &&
                trace.Disposals.Count == 0,
            "File opening, session creation, and normalization are deferred.");

        List<YoloVideoEvent> observed = await CollectAsync(stream);
        Check(factory.OpenFileCalls == 1 && factory.OpenFilePath == "capture.mp4",
            "One file source is opened for one enumeration.");
        Check(ReferenceEquals(factory.FileOptions, decoder),
            "The file decoder options are forwarded unchanged.");
        Check(observer.NormalizedOptions is { Mode: YoloVideoMode.Offline } normalized &&
                !ReferenceEquals(normalized, callerOptions) &&
                normalized.TargetFramesPerSecond == 12 &&
                normalized.MaximumQueuedFrames == 2,
            "File video options are copied and normalized to Offline.");
        Check(callerOptions.Mode == YoloVideoMode.Live,
            "The caller's file video options are never mutated.");
        Check(observed.SequenceEqual(ExpectedEvents),
            "File convenience forwards frames and transitions by reference.");
        Check(trace.Disposals.SequenceEqual(
                new[] { "iterator", "video session", "source" }),
            "Normal file completion disposes every owned resource exactly once.");
    }

    private static async Task VerifyRtspAndOptionsAsync(YoloModel model)
    {
        var trace = new TestTrace();
        var factory = new TestFactory(ExpectedEvents, trace);
        var observer = new TestObserver();
        var rtspOptions = new FfmpegRtspOptions
        {
            Decoder = new FfmpegVideoOptions { DecoderThreads = 2 },
            MaximumReconnectAttempts = 5,
        };
        var callerOptions = new YoloVideoOptions
        {
            Mode = YoloVideoMode.Offline,
            TargetFramesPerSecond = 7,
        };
        var uri = new Uri("rtsp://camera.example/live");

        List<YoloVideoEvent> observed = await CollectAsync(
            YoloMediaModelExtensions.DetectRtspAsync(
                model,
                uri,
                rtspOptions,
                callerOptions,
                CancellationToken.None,
                factory,
                observer));
        Check(factory.ConnectRtspCalls == 1 && ReferenceEquals(factory.RtspUri, uri),
            "One RTSP source is connected for one enumeration.");
        Check(ReferenceEquals(factory.RtspOptions, rtspOptions),
            "The RTSP options are forwarded unchanged.");
        Check(observer.NormalizedOptions is { Mode: YoloVideoMode.Live } normalized &&
                !ReferenceEquals(normalized, callerOptions) &&
                normalized.TargetFramesPerSecond == 7,
            "RTSP video options are copied and normalized to Live.");
        Check(callerOptions.Mode == YoloVideoMode.Offline,
            "The caller's RTSP video options are never mutated.");
        Check(observed.SequenceEqual(ExpectedEvents),
            "RTSP convenience forwards frames and transitions by reference.");
        Check(trace.Disposals.SequenceEqual(
                new[] { "iterator", "video session", "source" }),
            "RTSP completion disposes every owned resource exactly once.");
    }

    private static async Task VerifyFaultAsync(YoloModel model)
    {
        var trace = new TestTrace();
        var expected = new TestProcessException();
        var factory = new TestFactory(ExpectedEvents, trace, expected);
        await ExpectExactAsync<TestProcessException>(
            async () => await CollectAsync(
                YoloMediaModelExtensions.DetectVideoFileAsync(
                    model,
                    "fault.mp4",
                    null,
                    null,
                    CancellationToken.None,
                    factory,
                    new TestObserver())),
            "A processing fault is rethrown unchanged.", expected);
        AssertDisposalOrder(trace);
    }

    private static async Task VerifyCancellationAsync(YoloModel model)
    {
        var trace = new TestTrace();
        var factory = new TestFactory(ExpectedEvents, trace);
        using var cancellation = new CancellationTokenSource();
        IAsyncEnumerator<YoloVideoEvent> iterator =
            YoloMediaModelExtensions.DetectRtspAsync(
                    model,
                    new Uri("rtsp://camera.example/cancel"),
                    null,
                    null,
                    cancellation.Token,
                    factory,
                    new TestObserver())
                .GetAsyncEnumerator(cancellation.Token);
        Check(await iterator.MoveNextAsync(), "Cancellation first yields a transition.");
        cancellation.Cancel();
        OperationCanceledException observed = await ExpectExactAsync<OperationCanceledException>(
            async () => await iterator.MoveNextAsync(),
            "Caller cancellation is observed from the owned pipeline.");
        Check(observed.CancellationToken == cancellation.Token,
            "Cancellation preserves the caller token.");
        await iterator.DisposeAsync();
        AssertDisposalOrder(trace);
    }

    private static async Task VerifyBreakAsync(YoloModel model)
    {
        var trace = new TestTrace();
        var factory = new TestFactory(ExpectedEvents, trace);
        await foreach (YoloVideoEvent item in
            YoloMediaModelExtensions.DetectVideoFileAsync(
                model,
                "break.mp4",
                null,
                null,
                CancellationToken.None,
                factory,
                new TestObserver()))
        {
            Check(ReferenceEquals(item, ExpectedEvents[0]),
                "A consumer break observes the first exact event.");
            break;
        }
        AssertDisposalOrder(trace);
    }

    private static async Task VerifyManualDisposalAsync(YoloModel model)
    {
        var trace = new TestTrace();
        var factory = new TestFactory(ExpectedEvents, trace);
        IAsyncEnumerator<YoloVideoEvent> iterator =
            YoloMediaModelExtensions.DetectVideoFileAsync(
                    model,
                    "dispose.mp4",
                    null,
                    null,
                    CancellationToken.None,
                    factory,
                    new TestObserver())
                .GetAsyncEnumerator();
        Check(await iterator.MoveNextAsync(), "Manual disposal first yields an event.");
        await iterator.DisposeAsync();
        AssertDisposalOrder(trace);
    }

    private static async Task VerifyPartialAcquisitionAsync(YoloModel model)
    {
        var openFailure = new TestOpenException();
        var openFactory = new TestFactory(ExpectedEvents, new TestTrace())
        {
            OpenFailure = openFailure,
        };
        await ExpectExactAsync<TestOpenException>(
            async () => await CollectAsync(
                YoloMediaModelExtensions.DetectVideoFileAsync(
                    model,
                    "open-failure.mp4",
                    null,
                    null,
                    CancellationToken.None,
                    openFactory,
                    new TestObserver())),
            "Source opening preserves the original failure.", openFailure);
        Check(openFactory.SessionCreateCalls == 0,
            "A failed source acquisition does not create a session.");
        Check(openFactory.Source.DisposalCount == 0,
            "A source that was never acquired is not disposed.");

        var sessionFailureTrace = new TestTrace();
        var sessionFailure = new TestSessionCreateException();
        var sessionFactory = new TestFactory(ExpectedEvents, sessionFailureTrace)
        {
            SessionCreateFailure = sessionFailure,
        };
        await ExpectExactAsync<TestSessionCreateException>(
            async () => await CollectAsync(
                YoloMediaModelExtensions.DetectVideoFileAsync(
                    model,
                    "session-failure.mp4",
                    null,
                    null,
                    CancellationToken.None,
                    sessionFactory,
                    new TestObserver())),
            "Session creation preserves the original failure.", sessionFailure);
        Check(sessionFailureTrace.Disposals.SequenceEqual(new[] { "source" }),
            "A partially acquired source is disposed after session creation fails.");

        var iteratorFailureTrace = new TestTrace();
        var iteratorFailure = new TestProcessException();
        var iteratorFactory = new TestFactory(ExpectedEvents, iteratorFailureTrace)
        {
            ProcessAcquisitionFailure = iteratorFailure,
        };
        await ExpectExactAsync<TestProcessException>(
            async () => await CollectAsync(
                YoloMediaModelExtensions.DetectVideoFileAsync(
                    model,
                    "iterator-failure.mp4",
                    null,
                    null,
                    CancellationToken.None,
                    iteratorFactory,
                    new TestObserver())),
            "Iterator acquisition preserves the original failure.", iteratorFailure);
        Check(iteratorFailureTrace.Disposals.SequenceEqual(
                new[] { "video session", "source" }),
            "Partial iterator acquisition disposes session and source only.");

        var enumeratorFailureTrace = new TestTrace();
        var enumeratorFailure = new TestProcessException();
        var enumeratorFactory = new TestFactory(ExpectedEvents, enumeratorFailureTrace)
        {
            EnumeratorAcquisitionFailure = enumeratorFailure,
        };
        await ExpectExactAsync<TestProcessException>(
            async () => await CollectAsync(
                YoloMediaModelExtensions.DetectVideoFileAsync(
                    model,
                    "enumerator-failure.mp4",
                    null,
                    null,
                    CancellationToken.None,
                    enumeratorFactory,
                    new TestObserver())),
            "GetAsyncEnumerator preserves the original failure.", enumeratorFailure);
        Check(enumeratorFailureTrace.Disposals.SequenceEqual(
                new[] { "video session", "source" }),
            "Partial enumerator acquisition disposes session and source only.");
    }

    private static async Task VerifyCleanupFailureAsync(YoloModel model)
    {
        var trace = new TestTrace();
        var processingFailure = new TestProcessException();
        var cleanupFailure = new TestCleanupException();
        var factory = new TestFactory(ExpectedEvents, trace, processingFailure)
        {
            IteratorDisposeFailure = cleanupFailure,
        };
        AggregateException observed = await ExpectExactAsync<AggregateException>(
            async () => await CollectAsync(
                YoloMediaModelExtensions.DetectVideoFileAsync(
                    model,
                    "cleanup-failure.mp4",
                    null,
                    null,
                    CancellationToken.None,
                    factory,
                    new TestObserver())),
            "Processing and cleanup failures are aggregated.");
        Check(observed.InnerExceptions.Count == 2 &&
                ReferenceEquals(observed.InnerExceptions[0], processingFailure) &&
                ReferenceEquals(observed.InnerExceptions[1], cleanupFailure),
            "The original processing failure stays first in the cleanup aggregate.");
        AssertDisposalOrder(trace);
    }

    private static async Task VerifyPublicFilePathAsync(YoloModel model)
    {
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 0,
            "The convenience command starts without a test-owned native lifetime.");
        string fixtureRoot = Path.Combine(AppContext.BaseDirectory, "fixtures", "video");
        FfmpegFixtureManifest manifest =
            FfmpegFixtureManifestTests.Load(fixtureRoot).Primary("h264-1080p");
        IAsyncEnumerator<YoloVideoEvent> iterator = model.DetectVideoFileAsync(
                manifest.MediaPath,
                FfmpegFileDecodeTests.ToOptions(manifest.Options))
            .GetAsyncEnumerator();
        Check(await iterator.MoveNextAsync() &&
                iterator.Current.Kind == YoloVideoEventKind.Transition &&
                iterator.Current.Transition?.Kind == YoloVideoReadKind.Connected,
            "The public API opens and emits Connected without manual native initialization.");
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 1,
            "The convenience package owns one exact native runtime lifetime.");
        Check(await iterator.MoveNextAsync() &&
                iterator.Current.Kind == YoloVideoEventKind.Frame &&
                iterator.Current.Frame?.Frame.SequenceNumber == 1 &&
                iterator.Current.Frame.Boxes.Length == manifest.Frames[0].Boxes.Count,
            "The public file API decodes and detects the first frame.");
        await iterator.DisposeAsync();
        Check(FfmpegNativeLibrary.ActiveLifetimeCount == 1 && model.HasInferenceForTest,
            "Public iterator disposal keeps the process native graph and caller model alive.");
    }

    private static void VerifyPublicApi()
    {
        MethodInfo file = VerifyMethod(
            "DetectVideoFileAsync",
            typeof(YoloModel),
            typeof(string),
            typeof(FfmpegVideoOptions),
            typeof(YoloVideoOptions),
            typeof(CancellationToken));
        MethodInfo rtsp = VerifyMethod(
            "DetectRtspAsync",
            typeof(YoloModel),
            typeof(Uri),
            typeof(FfmpegRtspOptions),
            typeof(YoloVideoOptions),
            typeof(CancellationToken));
        Check(file.ReturnType == typeof(IAsyncEnumerable<YoloVideoEvent>) &&
                rtsp.ReturnType == typeof(IAsyncEnumerable<YoloVideoEvent>),
            "Convenience methods return IAsyncEnumerable<YoloVideoEvent> exactly.");
        Check(file.GetCustomAttribute<ExtensionAttribute>() is not null &&
                rtsp.GetCustomAttribute<ExtensionAttribute>() is not null,
            "Convenience methods are extension methods on YoloModel.");
        Check(file.ReturnType.GenericTypeArguments.Single() == typeof(YoloVideoEvent) &&
                rtsp.ReturnType.GenericTypeArguments.Single() == typeof(YoloVideoEvent),
            "Every convenience result element is YoloVideoEvent, not YoloVideoFrameResult.");
    }

    private static MethodInfo VerifyMethod(string name, params Type[] parameterTypes)
    {
        MethodInfo method = typeof(YoloMediaModelExtensions)
            .GetMethods(BindingFlags.Public | BindingFlags.Static)
            .Single(item => item.Name == name &&
                item.GetParameters().Select(parameter => parameter.ParameterType)
                    .SequenceEqual(parameterTypes));
        ParameterInfo[] parameters = method.GetParameters();
        Check(parameters[2].HasDefaultValue && parameters[3].HasDefaultValue &&
                parameters[4].HasDefaultValue,
            name + " keeps the frozen optional parameter suffix.");
        return method;
    }

    private static void VerifyProjectGraph()
    {
        string root = FindRepositoryRoot();
        string mediaName = "Maomi.LLM.Runtime.Vision.Yolo.Media.csproj";
        string[] sourceProjects =
        [
            "src/Maomi.LLM.Image/Maomi.LLM.Image.csproj",
            "src/Maomi.LLM.Runtime.Vision.Video/Maomi.LLM.Runtime.Vision.Video.csproj",
            "src/Maomi.LLM.Runtime.Vision.Video.FFmpeg/Maomi.LLM.Runtime.Vision.Video.FFmpeg.csproj",
            "src/Maomi.LLM.Runtime.Vision.Yolo/Maomi.LLM.Runtime.Vision.Yolo.csproj",
            "src/Maomi.LLM.Runtime.Vision.StbImageSharp/Maomi.LLM.Runtime.Vision.StbImageSharp.csproj",
        ];
        foreach (string relative in sourceProjects)
        {
            Check(ReadProjectReferences(root, relative)
                    .All(reference => !reference.EndsWith(mediaName, StringComparison.Ordinal)),
                relative + " has no back-reference to Yolo.Media.");
        }

        string mediaRelative =
            "src/Maomi.LLM.Runtime.Vision.Yolo.Media/" + mediaName;
        string[] expectedDirectReferences =
        [
            "Maomi.LLM.Runtime.Vision.StbImageSharp.csproj",
            "Maomi.LLM.Runtime.Vision.Video.FFmpeg.csproj",
        ];
        Check(ReadProjectReferences(root, mediaRelative)
                .Select(Path.GetFileName)
                .Order(StringComparer.Ordinal)
                .SequenceEqual(expectedDirectReferences.Order(StringComparer.Ordinal)),
            "Yolo.Media directly references only FFmpeg and StbImageSharp convenience dependencies.");

        string[] directDualConsumers = Directory.EnumerateFiles(
                Path.Combine(root, "src"), "*.csproj", SearchOption.AllDirectories)
            .Where(path =>
            {
                string[] references = ReadProjectReferences(path);
                return references.Any(reference => reference.EndsWith(
                        "Maomi.LLM.Runtime.Vision.Video.FFmpeg.csproj",
                        StringComparison.Ordinal)) &&
                    references.Any(reference => reference.EndsWith(
                        "Maomi.LLM.Runtime.Vision.StbImageSharp.csproj",
                        StringComparison.Ordinal));
            })
            .Select(path => Path.GetFileName(path))
            .ToArray();
        Check(directDualConsumers.SequenceEqual([mediaName]),
            "Yolo.Media is the only direct convenience layer combining FFmpeg and encoded images.");
    }

    private static string[] ReadProjectReferences(string root, string relative) =>
        ReadProjectReferences(Path.Combine(root, relative.Replace('/', Path.DirectorySeparatorChar)));

    private static string[] ReadProjectReferences(string projectPath) =>
        XDocument.Load(projectPath)
            .Descendants("ProjectReference")
            .Attributes("Include")
            .Select(attribute => attribute.Value.Replace(
                Path.AltDirectorySeparatorChar, Path.DirectorySeparatorChar))
            .ToArray();

    private static string FindRepositoryRoot()
    {
        DirectoryInfo? directory = new(AppContext.BaseDirectory);
        while (directory is not null)
        {
            if (File.Exists(Path.Combine(directory.FullName, "Maomi.LLM.slnx")))
                return directory.FullName;
            directory = directory.Parent;
        }
        directory = new DirectoryInfo(Directory.GetCurrentDirectory());
        while (directory is not null)
        {
            if (File.Exists(Path.Combine(directory.FullName, "Maomi.LLM.slnx")))
                return directory.FullName;
            directory = directory.Parent;
        }
        throw new InvalidOperationException("The repository root could not be located.");
    }

    private static void AssertDisposalOrder(TestTrace trace) =>
        Check(trace.Disposals.SequenceEqual(
                new[] { "iterator", "video session", "source" }) &&
            trace.Disposals.Count == 3,
            "Cleanup is iterator, video session, source exactly once.");

    private static async Task<List<YoloVideoEvent>> CollectAsync(
        IAsyncEnumerable<YoloVideoEvent> events)
    {
        var observed = new List<YoloVideoEvent>();
        await foreach (YoloVideoEvent item in events)
            observed.Add(item);
        return observed;
    }

    private static YoloVideoEvent[] CreateExpectedEvents()
    {
        YoloVideoGeometry geometry = new(640, 360, 640, 360, 640, 360, 1920, 0, 1, 1);
        return
        [
            YoloVideoEvent.FromTransition(new YoloVideoSourceTransition(
                YoloVideoReadKind.Connected,
                0,
                0,
                YoloVideoReconnectReason.None,
                TimeSpan.Zero)),
            YoloVideoEvent.FromFrame(new YoloVideoFrameResult(
                new YoloVideoFrameInfo(1, 0, null, 100, geometry),
                [new YoloBox(1, 2, 3, 4, 0, "object", 0.9f)],
                TimeSpan.Zero,
                TimeSpan.FromMilliseconds(2),
                TimeSpan.FromMilliseconds(1),
                0)),
            YoloVideoEvent.FromTransition(new YoloVideoSourceTransition(
                YoloVideoReadKind.Reconnecting,
                0,
                1,
                YoloVideoReconnectReason.ReadTimeout,
                TimeSpan.FromMilliseconds(5))),
        ];
    }

    private static async Task<TException> ExpectExactAsync<TException>(
        Func<Task> action,
        string message,
        TException? expected = null)
        where TException : Exception
    {
        try
        {
            await action();
        }
        catch (TException error)
        {
            if (expected is not null)
                Check(ReferenceEquals(error, expected), message + " The instance is preserved.");
            return error;
        }
        catch (Exception error)
        {
            throw new InvalidOperationException(message + " An unexpected exception type was thrown.", error);
        }
        throw new InvalidOperationException(message + " No exception was thrown.");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException(message);
    }

    private sealed class TestFactory : IYoloMediaFactory
    {
        private readonly YoloVideoEvent[] _events;
        private readonly TestTrace _trace;
        private readonly Exception? _processFailure;

        internal TestFactory(
            YoloVideoEvent[] events,
            TestTrace trace,
            Exception? processFailure = null)
        {
            _events = events;
            _trace = trace;
            _processFailure = processFailure;
            Source = new TestSource(trace);
        }

        internal TestSource Source { get; }
        internal Exception? OpenFailure { get; init; }
        internal Exception? SessionCreateFailure { get; init; }
        internal Exception? ProcessAcquisitionFailure { get; init; }
        internal Exception? EnumeratorAcquisitionFailure { get; init; }
        internal Exception? IteratorDisposeFailure { get; init; }
        internal int OpenFileCalls { get; private set; }
        internal int ConnectRtspCalls { get; private set; }
        internal int SessionCreateCalls { get; private set; }
        internal string? OpenFilePath { get; private set; }
        internal FfmpegVideoOptions? FileOptions { get; private set; }
        internal Uri? RtspUri { get; private set; }
        internal FfmpegRtspOptions? RtspOptions { get; private set; }

        public ValueTask<IYoloVideoSource> OpenFileAsync(
            string path,
            FfmpegVideoOptions? options,
            CancellationToken cancellationToken)
        {
            OpenFileCalls++;
            OpenFilePath = path;
            FileOptions = options;
            if (OpenFailure is not null)
                return ValueTask.FromException<IYoloVideoSource>(OpenFailure);
            return ValueTask.FromResult<IYoloVideoSource>(Source);
        }

        public ValueTask<IYoloVideoSource> ConnectRtspAsync(
            Uri uri,
            FfmpegRtspOptions? options,
            CancellationToken cancellationToken)
        {
            ConnectRtspCalls++;
            RtspUri = uri;
            RtspOptions = options;
            if (OpenFailure is not null)
                return ValueTask.FromException<IYoloVideoSource>(OpenFailure);
            return ValueTask.FromResult<IYoloVideoSource>(Source);
        }

        public IYoloMediaSession CreateSession(YoloModel model)
        {
            SessionCreateCalls++;
            if (SessionCreateFailure is not null)
                throw SessionCreateFailure;
            return new TestSession(
                _events,
                _trace,
                _processFailure,
                ProcessAcquisitionFailure,
                EnumeratorAcquisitionFailure,
                IteratorDisposeFailure);
        }
    }

    private sealed class TestSession : IYoloMediaSession
    {
        private readonly YoloVideoEvent[] _events;
        private readonly TestTrace _trace;
        private readonly Exception? _processFailure;
        private readonly Exception? _processAcquisitionFailure;
        private readonly Exception? _enumeratorAcquisitionFailure;
        private readonly Exception? _iteratorDisposeFailure;

        internal TestSession(
            YoloVideoEvent[] events,
            TestTrace trace,
            Exception? processFailure,
            Exception? processAcquisitionFailure,
            Exception? enumeratorAcquisitionFailure,
            Exception? iteratorDisposeFailure)
        {
            _events = events;
            _trace = trace;
            _processFailure = processFailure;
            _processAcquisitionFailure = processAcquisitionFailure;
            _enumeratorAcquisitionFailure = enumeratorAcquisitionFailure;
            _iteratorDisposeFailure = iteratorDisposeFailure;
        }

        internal int DisposalCount { get; private set; }

        public IAsyncEnumerable<YoloVideoEvent> ProcessAsync(
            IYoloVideoSource source,
            YoloVideoOptions options,
            CancellationToken cancellationToken)
        {
            if (_processAcquisitionFailure is not null)
                throw _processAcquisitionFailure;
            return new TestSequence(
                _events,
                _trace,
                _processFailure,
                _enumeratorAcquisitionFailure,
                _iteratorDisposeFailure);
        }

        public ValueTask DisposeAsync()
        {
            DisposalCount++;
            _trace.Disposals.Add("video session");
            return ValueTask.CompletedTask;
        }
    }

    private sealed class TestSource : IYoloVideoSource
    {
        private readonly TestTrace _trace;

        internal TestSource(TestTrace trace)
        {
            _trace = trace;
            Info = new YoloVideoSourceInfo(
                new YoloVideoGeometry(640, 360, 640, 360, 640, 360, 1920, 0, 1, 1),
                3L * 640 * 360,
                30,
                null);
        }

        public YoloVideoSourceInfo Info { get; }
        internal int DisposalCount { get; private set; }

        public ValueTask<YoloVideoReadResult> ReadAsync(
            CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public ValueTask DisposeAsync()
        {
            DisposalCount++;
            _trace.Disposals.Add("source");
            return ValueTask.CompletedTask;
        }
    }

    private sealed class TestSequence : IAsyncEnumerable<YoloVideoEvent>
    {
        private readonly YoloVideoEvent[] _events;
        private readonly TestTrace _trace;
        private readonly Exception? _processFailure;
        private readonly Exception? _enumeratorAcquisitionFailure;
        private readonly Exception? _iteratorDisposeFailure;

        internal TestSequence(
            YoloVideoEvent[] events,
            TestTrace trace,
            Exception? processFailure,
            Exception? enumeratorAcquisitionFailure,
            Exception? iteratorDisposeFailure)
        {
            _events = events;
            _trace = trace;
            _processFailure = processFailure;
            _enumeratorAcquisitionFailure = enumeratorAcquisitionFailure;
            _iteratorDisposeFailure = iteratorDisposeFailure;
        }

        public IAsyncEnumerator<YoloVideoEvent> GetAsyncEnumerator(
            CancellationToken cancellationToken = default)
        {
            if (_enumeratorAcquisitionFailure is not null)
                throw _enumeratorAcquisitionFailure;
            return new TestEnumerator(
                _events,
                _trace,
                _processFailure,
                _iteratorDisposeFailure,
                cancellationToken);
        }
    }

    private sealed class TestEnumerator : IAsyncEnumerator<YoloVideoEvent>
    {
        private readonly YoloVideoEvent[] _events;
        private readonly TestTrace _trace;
        private readonly Exception? _processFailure;
        private readonly Exception? _disposeFailure;
        private readonly CancellationToken _cancellationToken;
        private int _index;

        internal TestEnumerator(
            YoloVideoEvent[] events,
            TestTrace trace,
            Exception? processFailure,
            Exception? disposeFailure,
            CancellationToken cancellationToken)
        {
            _events = events;
            _trace = trace;
            _processFailure = processFailure;
            _disposeFailure = disposeFailure;
            _cancellationToken = cancellationToken;
            Current = null!;
        }

        public YoloVideoEvent Current { get; private set; }

        public ValueTask<bool> MoveNextAsync()
        {
            _cancellationToken.ThrowIfCancellationRequested();
            if (_index < _events.Length)
            {
                Current = _events[_index++];
                return ValueTask.FromResult(true);
            }
            if (_processFailure is not null)
                return ValueTask.FromException<bool>(_processFailure);
            return ValueTask.FromResult(false);
        }

        public ValueTask DisposeAsync()
        {
            _trace.Disposals.Add("iterator");
            return _disposeFailure is null
                ? ValueTask.CompletedTask
                : ValueTask.FromException(_disposeFailure);
        }
    }

    private sealed class TestObserver : IYoloMediaObserver
    {
        internal YoloVideoOptions? NormalizedOptions { get; private set; }

        public void VideoOptionsNormalized(YoloVideoOptions options) =>
            NormalizedOptions = options;

        public void Disposing(YoloMediaResource resource)
        {
        }
    }

    private sealed class TestTrace
    {
        internal List<string> Disposals { get; } = [];
    }

    private sealed class TestProcessException : Exception;
    private sealed class TestOpenException : Exception;
    private sealed class TestSessionCreateException : Exception;
    private sealed class TestCleanupException : Exception;
}
