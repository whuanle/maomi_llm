using System.Reflection;
using System.Security.Cryptography;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

internal static class YoloVideoSessionTests
{
    internal static async Task RunAsync(ManagedVideoFixture fixture)
    {
        await RunOneShotAndExtensionAsync(fixture);
        await RunConcurrentIteratorAsync(fixture);
        await RunEofFaultAndCancellationAsync(fixture);
        await RunEarlyBreakAsync(fixture);
        await RunEarlyBreakFaultAsync(fixture);
        await RunSharedDisposalAsync(fixture);
        await RunCleanupFailureAsync(fixture);
        await RunRejectedOwnerFailureAsync(fixture);
        await RunCancellationCallbackFailuresAsync(fixture);
        Console.WriteLine("PASS YOLO video managed session lifecycle.");
    }

    private static async Task RunOneShotAndExtensionAsync(ManagedVideoFixture fixture)
    {
        SyntheticVideoSource source = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1),
            SyntheticVideoSource.EndOfStream(),
        ]);
        YoloVideoSession session = fixture.Model.CreateVideoSession();
        IAsyncEnumerable<YoloVideoEvent> inert = session.ProcessAsync(source);
        Check(source.ReadCount == 0,
            "Constructing ProcessAsync is inert and reads no frame.");
        List<YoloVideoEvent> events = await CollectAsync(inert);
        Check(FrameSequences(events).SequenceEqual(new long[] { 1 }),
            "The model extension creates a working video session.");
        await session.DisposeAsync();

        var probe = new BlockingVideoProbe();
        VideoImageViewTests.DirectZeroCopyBridgeAudit bridgeAudit =
            VideoImageViewTests.AssertDirectZeroCopyBridge();
        SyntheticVideoSource probedSource = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1),
            SyntheticVideoSource.EndOfStream(),
        ]);
        await using YoloVideoSession probedSession = YoloVideoSession.Create(fixture.Model, probe);
        List<YoloVideoEvent> probedEvents = await CollectAsync(
            probedSession.ProcessAsync(probedSource));
        Check(probedEvents.Single(item => item.Kind == YoloVideoEventKind.Frame)
                .Frame!.Boxes.Length == 2,
            "The borrowed one-frame image is processed successfully.");
        Check(probe.BorrowedImageViews.Count == bridgeAudit.GetImageViewCalls &&
            bridgeAudit.GetImageViewCalls == 1,
            "The runtime borrowed callback count equals the single real GetImageView IL call.");
        Check(probe.CallbackEvents
                .Select(item => item.Kind)
                .SequenceEqual([
                    VideoProbeCallbackKind.BorrowedImageView,
                    VideoProbeCallbackKind.BeforeDetect,
                    VideoProbeCallbackKind.AfterDetect,
                ]) &&
            probe.CallbackEvents.All(item => item.SequenceNumber == 1) &&
            bridgeAudit.BorrowedImageViewCalls == 1 &&
            bridgeAudit.BeforeDetectCalls == 1 &&
            bridgeAudit.DetectCalls == 1 &&
            bridgeAudit.AfterDetectCalls == 1,
            "The runtime source hook observes borrow before the statically required Detect call.");
        BorrowedVideoImageView borrowed = probe.BorrowedImageViews.Single();
        Check(borrowed.SequenceNumber == 1 &&
            borrowed.Width == 1 && borrowed.Height == 1 && borrowed.StrideBytes == 3,
            "The borrowed event reports the exact frame shape.");

        await ExpectExactAsync<InvalidOperationException>(async () =>
            await ConsumeAsync(session.ProcessAsync(SyntheticVideoSource.Script([
                SyntheticVideoSource.EndOfStream(),
            ]))), "A completed/disposed one-shot session cannot be reused.");

        var second = fixture.Model.CreateVideoSession();
        Task firstTask = second.DisposeAsync().AsTask();
        Task anotherTask = second.DisposeAsync().AsTask();
        Check(ReferenceEquals(firstTask, anotherTask),
            "Ready-state concurrent disposal returns the same completed cleanup task.");
        await firstTask;
    }

    private static async Task RunConcurrentIteratorAsync(ManagedVideoFixture fixture)
    {
        var readGate = new SyntheticReadGate();
        SyntheticVideoSource source = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Block(readGate),
        ]);
        await using var session = YoloVideoSession.Create(fixture.Model);
        IAsyncEnumerator<YoloVideoEvent> first = session.ProcessAsync(source)
            .GetAsyncEnumerator();
        IAsyncEnumerator<YoloVideoEvent> second = session.ProcessAsync(source)
            .GetAsyncEnumerator();
        Task<bool> firstMove = first.MoveNextAsync().AsTask();
        await readGate.Entered.WaitAsync(TimeSpan.FromSeconds(10));
        await ExpectExactAsync<InvalidOperationException>(async () =>
            await second.MoveNextAsync(),
            "A second active iterator is rejected atomically.");
        await second.DisposeAsync();
        await session.DisposeAsync();
        await firstMove;
        await first.DisposeAsync();
        AssertZeroOwners(source, session, "concurrent iterator cleanup");
    }

    private static async Task RunEofFaultAndCancellationAsync(ManagedVideoFixture fixture)
    {
        SyntheticVideoSource eofSource = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1),
            SyntheticVideoSource.Frame(2),
            SyntheticVideoSource.EndOfStream(),
        ]);
        await using (var eofSession = YoloVideoSession.Create(fixture.Model))
        {
            List<YoloVideoEvent> events = await CollectAsync(eofSession.ProcessAsync(eofSource));
            Check(FrameSequences(events).SequenceEqual(new long[] { 1, 2 }),
                "EOF completes only after all admitted events drain.");
            Check(GetModelSessionCount(fixture.Model) == 1,
                "Normal EOF leaves the underlying YoloSession alive.");
        }
        Check(GetModelSessionCount(fixture.Model) == 0,
            "Explicit disposal releases the completed session exactly once.");

        var fault = new SyntheticSourceException();
        var faultProbe = new BlockingVideoProbe(blockAfterSequence: 1);
        SyntheticVideoSource faultSource = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1, arrivalTicks: System.Diagnostics.Stopwatch.GetTimestamp()),
            SyntheticVideoSource.Fault(fault),
        ]);
        await using var faultSession = YoloVideoSession.Create(fixture.Model, faultProbe);
        Task<List<YoloVideoEvent>> faulted = Task.Run(() =>
            CollectAsync(faultSession.ProcessAsync(faultSource)));
        await faultProbe.AfterEntered.WaitAsync(TimeSpan.FromSeconds(10));
        faultProbe.ReleaseAfter();
        SyntheticSourceException observed = await ExpectExactAsync<SyntheticSourceException>(
            async () => await faulted,
            "A source fault is observed after active-frame teardown.");
        Check(ReferenceEquals(observed, fault),
            "The original source fault is preserved.");
        AssertZeroOwners(faultSource, faultSession, "source fault");
        await faultSession.DisposeAsync();

        var cancelProbe = new BlockingVideoProbe(blockBeforeSequence: 1);
        var cancel = new CancellationTokenSource();
        SyntheticVideoSource cancelSource = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1, arrivalTicks: System.Diagnostics.Stopwatch.GetTimestamp()),
            SyntheticVideoSource.Block(new SyntheticReadGate()),
        ]);
        await using var cancelSession = YoloVideoSession.Create(fixture.Model, cancelProbe);
        Task<List<YoloVideoEvent>> cancelled = Task.Run(() =>
            CollectAsync(cancelSession.ProcessAsync(
                cancelSource,
                cancellationToken: cancel.Token)));
        await cancelProbe.Entered.WaitAsync(TimeSpan.FromSeconds(10));
        cancel.Cancel();
        cancelProbe.Release();
        await ExpectExactAsync<OperationCanceledException>(async () => await cancelled,
            "Caller cancellation is observed only after active-frame teardown.");
        AssertZeroOwners(cancelSource, cancelSession, "caller cancellation");
        await cancelSession.DisposeAsync();
    }

    private static async Task RunEarlyBreakAsync(ManagedVideoFixture fixture)
    {
        var blockedRead = new SyntheticReadGate();
        SyntheticVideoSource source = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1, arrivalTicks: System.Diagnostics.Stopwatch.GetTimestamp()),
            SyntheticVideoSource.Frame(2, arrivalTicks: System.Diagnostics.Stopwatch.GetTimestamp()),
            SyntheticVideoSource.Block(blockedRead),
        ]);
        YoloVideoSession session = YoloVideoSession.Create(fixture.Model);
        await using (IAsyncEnumerator<YoloVideoEvent> iterator = session.ProcessAsync(
            source,
            new YoloVideoOptions { MaximumQueuedFrames = 2 }).GetAsyncEnumerator())
        {
            Check(await iterator.MoveNextAsync() &&
                iterator.Current.Transition?.Kind == YoloVideoReadKind.Connected,
                "Early-break test first observes Connected.");
            Check(await iterator.MoveNextAsync() &&
                iterator.Current.Frame?.Frame.SequenceNumber == 1,
                "Early-break test then produces the first frame.");
            await blockedRead.Entered.WaitAsync(TimeSpan.FromSeconds(10));
            Check(source.OutstandingOwners == 1,
                "Early-break setup holds one queued owner while the next read is pending.");
        }

        Check(blockedRead.CancellationObservations == 1,
            "Iterator finalization cancels and awaits the blocked producer read.");
        AssertZeroOwners(source, session, "early iterator break");
        Check(GetLifecycleState(session) == "Completed",
            "A normal iterator early break publishes Completed.");
        Check(GetModelSessionCount(fixture.Model) == 1,
            "Early break completes stream teardown but leaves YoloSession alive.");
        await session.DisposeAsync();
        Check(GetModelSessionCount(fixture.Model) == 0,
            "Explicit session disposal releases the underlying YoloSession once.");
        Check(source.DisposeCount == 0, "Early break never disposes the borrowed source.");
    }

    private static async Task RunEarlyBreakFaultAsync(ManagedVideoFixture fixture)
    {
        var fault = new SyntheticSourceException();
        var probe = new BlockingVideoProbe(blockAfterSequence: 1);
        SyntheticVideoSource source = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1),
            SyntheticVideoSource.Fault(fault),
        ]);
        var session = YoloVideoSession.Create(fixture.Model, probe);
        IAsyncEnumerator<YoloVideoEvent> iterator = session.ProcessAsync(source)
            .GetAsyncEnumerator();
        Check(await iterator.MoveNextAsync() &&
            iterator.Current.Transition?.Kind == YoloVideoReadKind.Connected,
            "Early-break fault setup first observes Connected.");
        Task<bool> processing = Task.Run(async () => await iterator.MoveNextAsync());
        await probe.AfterEntered.WaitAsync(TimeSpan.FromSeconds(10));
        await WaitUntilAsync(() => source.ReadCount >= 3,
            "Early-break fault setup reaches the queued producer fault.");
        probe.ReleaseAfter();
        Check(await processing, "The admitted event reaches the iterator before its fault.");

        SyntheticSourceException observed =
            await ExpectExactAsync<SyntheticSourceException>(
                async () => await iterator.DisposeAsync(),
                "Early iterator break observes the already-queued producer fault.");
        Check(ReferenceEquals(observed, fault),
            "Early iterator break preserves the exact producer exception.");
        Check(GetLifecycleState(session) == "Faulted",
            "Early-break producer teardown publishes Faulted.");
        AssertZeroOwners(source, session, "early iterator break fault");
        await session.DisposeAsync();
    }

    private static async Task RunSharedDisposalAsync(ManagedVideoFixture fixture)
    {
        var probe = new BlockingVideoProbe(blockBeforeActiveFrameDisposeSequence: 1);
        SyntheticVideoSource source = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1),
            SyntheticVideoSource.Block(new SyntheticReadGate()),
        ]);
        await using var session = YoloVideoSession.Create(fixture.Model, probe);
        IAsyncEnumerator<YoloVideoEvent> iterator = session.ProcessAsync(source)
            .GetAsyncEnumerator();
        Check(await iterator.MoveNextAsync() &&
            iterator.Current.Transition?.Kind == YoloVideoReadKind.Connected,
            "Shared disposal first observes Connected.");
        Task<bool> processing = Task.Run(async () =>
            await iterator.MoveNextAsync());
        await probe.ActiveFrameDisposeEntered.WaitAsync(TimeSpan.FromSeconds(10));
        Check(!processing.IsCompleted && source.OutstandingOwners == 1,
            "The disposal probe holds the mapped frame before active owner release.");

        Task first = session.DisposeAsync().AsTask();
        Task second = session.DisposeAsync().AsTask();
        Check(ReferenceEquals(first, second),
            "Concurrent disposing calls return the same pending cleanup task.");
        Check(!first.IsCompleted,
            "Explicit disposal stays pending through mapped active-frame disposal.");
        probe.ReleaseActiveFrameDispose();
        await first;
        Check(first.IsCompletedSuccessfully,
            "Shared processing disposal completes successfully after active teardown.");
        await processing;
        await iterator.DisposeAsync();
        AssertZeroOwners(source, session, "shared explicit disposal");
    }

    private static async Task RunRejectedOwnerFailureAsync(ManagedVideoFixture fixture)
    {
        foreach (bool invalidLength in new[] { false, true })
        {
            var source = SyntheticVideoSource.Script([
                SyntheticVideoSource.Connected(),
                SyntheticVideoSource.Frame(1, timestamp: new(0, 0, 1, 30)),
                SyntheticVideoSource.Frame(2, timestamp: new(1, 1, 1, 30),
                    exposedLengthAfterCreation: invalidLength ? 1 : null, throwOnDispose: true),
            ]);
            var session = fixture.Model.CreateVideoSession();
            var options = new YoloVideoOptions { MaximumQueuedFrames = 2, TargetFramesPerSecond = 5 };
            await using var iterator = session.ProcessAsync(source, options).GetAsyncEnumerator();
            Check(await iterator.MoveNextAsync() && iterator.Current.Transition is not null,
                "The consumer pauses after Connected while the producer rejects the second frame.");
            await WaitUntilAsync(() => source.OwnerDisposals == 1 && session.Statistics.CurrentOwnedFrames < 2,
                "The rejected owner must finish its cleanup.");
            Check(session.Statistics.CurrentOwnedFrames == 1 &&
                session.Statistics.CurrentOwnedBytes == source.Geometry.PixelExtentBytes,
                "A throwing owner must not release the preceding queued frame's reservation.");
            Check(await iterator.MoveNextAsync() && iterator.Current.Frame?.Frame.SequenceNumber == 1,
                "The first frame remains readable after the next frame's disposer fails.");
            try
            {
                await iterator.MoveNextAsync();
                throw new InvalidOperationException("A producer failure must reach the reader.");
            }
            catch (SyntheticOwnerDisposeException) when (!invalidLength) { }
            catch (YoloVideoSourceException) when (invalidLength) { }
            AssertZeroOwners(source, session, "throwing rejected frame");
            Check(source.OwnerDisposals == 2, "Both frame owners are released exactly once.");
            try { await session.DisposeAsync(); }
            catch (SyntheticOwnerDisposeException) when (invalidLength) { }
        }
    }

    private static async Task RunCleanupFailureAsync(ManagedVideoFixture fixture)
    {
        var probe = new BlockingVideoProbe(blockBeforeSequence: 1);
        SyntheticVideoSource source = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1),
            SyntheticVideoSource.Frame(2, throwOnDispose: true),
            SyntheticVideoSource.Block(new SyntheticReadGate()),
        ]);
        var session = YoloVideoSession.Create(fixture.Model, probe);
        IAsyncEnumerator<YoloVideoEvent> iterator = session.ProcessAsync(
            source,
            new YoloVideoOptions { MaximumQueuedFrames = 2 }).GetAsyncEnumerator();
        Check(await iterator.MoveNextAsync() &&
            iterator.Current.Transition?.Kind == YoloVideoReadKind.Connected,
            "Cleanup failure setup first observes Connected.");
        Task<bool> processing = Task.Run(async () =>
            await iterator.MoveNextAsync());
        await probe.Entered.WaitAsync(TimeSpan.FromSeconds(10));
        await WaitUntilAsync(() => source.ReadCount >= 4,
            "Cleanup-failure setup queues a throwing owner and starts a handoff read.");
        Task first = session.DisposeAsync().AsTask();
        Task second = session.DisposeAsync().AsTask();
        Check(ReferenceEquals(first, second),
            "Cleanup failure is shared by every disposer call.");
        probe.Release();

        SyntheticOwnerDisposeException firstError =
            await ExpectExactAsync<SyntheticOwnerDisposeException>(
                async () => await first,
                "Cleanup failure faults the shared disposal task.");
        SyntheticOwnerDisposeException secondError =
            await ExpectExactAsync<SyntheticOwnerDisposeException>(
                async () => await second,
                "Concurrent disposer observes the same cleanup failure.");
        Check(ReferenceEquals(firstError, secondError),
            "All disposal calls observe the exact shared cleanup exception.");
        SyntheticOwnerDisposeException iteratorError =
            await ExpectExactAsync<SyntheticOwnerDisposeException>(
                async () => await processing,
                "The active iterator observes the cleanup failure.");
        Check(ReferenceEquals(firstError, iteratorError),
            "The iterator and disposer share the exact cleanup exception.");
        try { await iterator.DisposeAsync(); } catch (SyntheticOwnerDisposeException) { }
        AssertZeroOwners(source, session, "cleanup failure");
    }

    private static async Task RunCancellationCallbackFailuresAsync(
        ManagedVideoFixture fixture)
    {
        var callbackError = new SyntheticCancellationCallbackException();
        var normalGate = new SyntheticReadGate();
        SyntheticVideoSource normalSource = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1),
            SyntheticVideoSource.Frame(2),
            SyntheticVideoSource.BlockWithThrowingCancellationCallback(
                normalGate,
                callbackError),
        ]);
        YoloVideoSession normalSession = YoloVideoSession.Create(fixture.Model);
        IAsyncEnumerator<YoloVideoEvent> normalIterator = normalSession.ProcessAsync(
            normalSource,
            new YoloVideoOptions { MaximumQueuedFrames = 2 }).GetAsyncEnumerator();
        Check(await normalIterator.MoveNextAsync() &&
            normalIterator.Current.Transition?.Kind == YoloVideoReadKind.Connected,
            "Callback finalization first observes Connected.");
        Check(await normalIterator.MoveNextAsync() &&
            normalIterator.Current.Frame?.Frame.SequenceNumber == 1,
            "Callback finalization observes one admitted frame.");
        await normalGate.Entered.WaitAsync(TimeSpan.FromSeconds(10));
        Check(normalSource.OutstandingOwners == 1,
            "Callback finalization retains one queued owner before teardown.");

        AggregateException normalError = await ExpectExactAsync<AggregateException>(
            async () => await normalIterator.DisposeAsync(),
            "Iterator finalization observes a throwing cancellation callback.");
        Check(normalError.Flatten().InnerExceptions.Any(item =>
                ReferenceEquals(item, callbackError)),
            "Iterator finalization preserves the exact callback exception.");
        Check(normalGate.CancellationObservations == 1,
            "Callback failure still cancels and joins the blocked producer read.");
        AssertZeroOwners(normalSource, normalSession,
            "iterator cancellation callback failure");
        Check(GetLifecycleState(normalSession) == "Faulted",
            "Callback failure faults normal iterator terminalization.");

        AggregateException disposalObservation =
            await ExpectExactAsync<AggregateException>(
                async () => await normalSession.DisposeAsync(),
                "Explicit disposal shares the retained callback failure.");
        Check(ReferenceEquals(normalError, disposalObservation),
            "Iterator and explicit disposal share the exact callback aggregate.");
        Check(GetLifecycleState(normalSession) == "DisposeFailed",
            "Callback cleanup failure publishes DisposeFailed.");

        var disposalCallbackError = new SyntheticCancellationCallbackException();
        var disposalGate = new SyntheticReadGate();
        SyntheticVideoSource disposalSource = SyntheticVideoSource.Script([
            SyntheticVideoSource.Connected(),
            SyntheticVideoSource.Frame(1),
            SyntheticVideoSource.Frame(2, throwOnDispose: true),
            SyntheticVideoSource.BlockWithThrowingCancellationCallback(
                disposalGate,
                disposalCallbackError),
        ]);
        YoloVideoSession disposalSession = YoloVideoSession.Create(fixture.Model);
        IAsyncEnumerator<YoloVideoEvent> disposalIterator = disposalSession.ProcessAsync(
            disposalSource,
            new YoloVideoOptions { MaximumQueuedFrames = 2 }).GetAsyncEnumerator();
        Check(await disposalIterator.MoveNextAsync() &&
            disposalIterator.Current.Transition?.Kind == YoloVideoReadKind.Connected,
            "Disposal callback setup first observes Connected.");
        Check(await disposalIterator.MoveNextAsync() &&
            disposalIterator.Current.Frame?.Frame.SequenceNumber == 1,
            "Disposal callback setup observes one admitted frame.");
        await disposalGate.Entered.WaitAsync(TimeSpan.FromSeconds(10));
        Check(disposalSource.OutstandingOwners == 1,
            "Explicit disposal callback retains one queued owner before teardown.");

        Task firstDisposal = disposalSession.DisposeAsync().AsTask();
        Task secondDisposal = disposalSession.DisposeAsync().AsTask();
        Check(ReferenceEquals(firstDisposal, secondDisposal),
            "Callback cleanup uses the single shared disposal task.");
        SyntheticOwnerDisposeException firstCleanup =
            await ExpectExactAsync<SyntheticOwnerDisposeException>(
                async () => await firstDisposal,
                "Real queued-owner cleanup outranks a cancellation callback failure.");
        SyntheticOwnerDisposeException secondCleanup =
            await ExpectExactAsync<SyntheticOwnerDisposeException>(
                async () => await secondDisposal,
                "Concurrent disposer observes the same primary cleanup exception.");
        Check(ReferenceEquals(firstCleanup, secondCleanup),
            "Concurrent disposal preserves the exact primary cleanup exception.");
        Check(disposalGate.CancellationObservations == 1,
            "Disposal callback failure still cancels and joins the producer.");

        SyntheticOwnerDisposeException iteratorCleanup =
            await ExpectExactAsync<SyntheticOwnerDisposeException>(
                async () => await disposalIterator.MoveNextAsync(),
                "The active iterator observes the primary cleanup exception after disposal.");
        Check(ReferenceEquals(firstCleanup, iteratorCleanup),
            "Iterator and disposal retain the exact primary cleanup failure.");
        try
        {
            await disposalIterator.DisposeAsync();
        }
        catch (SyntheticOwnerDisposeException)
        {
        }
        AssertZeroOwners(disposalSource, disposalSession,
            "explicit cancellation callback failure");
        Check(GetLifecycleState(disposalSession) == "DisposeFailed",
            "Explicit callback teardown publishes DisposeFailed after real cleanup fails.");
    }

    private static async Task<List<YoloVideoEvent>> CollectAsync(
        IAsyncEnumerable<YoloVideoEvent> events)
    {
        var items = new List<YoloVideoEvent>();
        await foreach (YoloVideoEvent item in events)
            items.Add(item);
        return items;
    }

    private static async Task ConsumeAsync(IAsyncEnumerable<YoloVideoEvent> events)
    {
        await foreach (YoloVideoEvent _ in events)
        {
        }
    }

    private static long[] FrameSequences(IEnumerable<YoloVideoEvent> events) => events
        .Where(item => item.Kind == YoloVideoEventKind.Frame)
        .Select(item => item.Frame!.Frame.SequenceNumber)
        .ToArray();

    private static int GetModelSessionCount(YoloModel model)
    {
        PropertyInfo property = typeof(YoloModel).GetProperty(
            "ActiveSessions",
            BindingFlags.Instance | BindingFlags.NonPublic) ??
            throw new InvalidOperationException("YoloModel active session property changed.");
        return (int)(property.GetValue(model) ??
            throw new InvalidOperationException("YoloModel active session count is null."));
    }

    private static string GetLifecycleState(YoloVideoSession session)
    {
        FieldInfo field = typeof(YoloVideoSession).GetField(
            "_state",
            BindingFlags.Instance | BindingFlags.NonPublic) ??
            throw new InvalidOperationException("YoloVideoSession state field changed.");
        return field.GetValue(session)?.ToString() ??
            throw new InvalidOperationException("YoloVideoSession state is null.");
    }

    private static async Task WaitUntilAsync(Func<bool> condition, string message)
    {
        System.Diagnostics.Stopwatch started = System.Diagnostics.Stopwatch.StartNew();
        while (!condition())
        {
            if (started.Elapsed > TimeSpan.FromSeconds(10))
                throw new InvalidOperationException("Timed out: " + message);
            await Task.Delay(10);
        }
    }

    private static void AssertZeroOwners(
        SyntheticVideoSource source,
        YoloVideoSession session,
        string scenario)
    {
        Check(source.OutstandingOwners == 0,
            $"Synthetic owners are zero after {scenario}.");
        Check(session.Statistics.CurrentOwnedFrames == 0 &&
            session.Statistics.CurrentOwnedBytes == 0,
            $"Session ownership counters are zero after {scenario}.");
    }

    private static async Task<TException> ExpectExactAsync<TException>(
        Func<Task> action,
        string message)
        where TException : Exception
    {
        try
        {
            await action();
        }
        catch (Exception error)
        {
            if (error.GetType() != typeof(TException))
                throw new InvalidOperationException(
                    $"{message}: expected {typeof(TException).Name}, got {error.GetType().Name}.",
                    error);
            return (TException)error;
        }

        throw new InvalidOperationException($"{message}: no exception was thrown.");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException("Test assertion failed: " + message);
    }
}

internal sealed class BlockingVideoProbe : IYoloVideoSessionProbe
{
    private readonly long? _blockBeforeSequence;
    private readonly long? _blockAfterSequence;
    private readonly long? _blockBeforeActiveFrameDisposeSequence;
    private readonly TaskCompletionSource BeforeSource =
        new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly TaskCompletionSource BeforeReleaseSource =
        new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly TaskCompletionSource AfterSource =
        new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly TaskCompletionSource AfterReleaseSource =
        new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly TaskCompletionSource ActiveFrameDisposeSource =
        new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly TaskCompletionSource ActiveFrameDisposeReleaseSource =
        new(TaskCreationOptions.RunContinuationsAsynchronously);
    private readonly List<BorrowedVideoImageView> _borrowedImageViews = [];
    private readonly List<VideoProbeCallbackEvent> _callbackEvents = [];

    internal BlockingVideoProbe(
        long? blockBeforeSequence = null,
        long? blockAfterSequence = null,
        long? blockBeforeActiveFrameDisposeSequence = null)
    {
        _blockBeforeSequence = blockBeforeSequence;
        _blockAfterSequence = blockAfterSequence;
        _blockBeforeActiveFrameDisposeSequence = blockBeforeActiveFrameDisposeSequence;
    }

    internal Task Entered => BeforeSource.Task;
    internal Task AfterEntered => AfterSource.Task;
    internal Task ActiveFrameDisposeEntered => ActiveFrameDisposeSource.Task;
    internal IReadOnlyList<BorrowedVideoImageView> BorrowedImageViews =>
        _borrowedImageViews;
    internal IReadOnlyList<VideoProbeCallbackEvent> CallbackEvents =>
        _callbackEvents;

    internal void Release() => BeforeReleaseSource.TrySetResult();
    internal void ReleaseAfter() => AfterReleaseSource.TrySetResult();
    internal void ReleaseActiveFrameDispose() =>
        ActiveFrameDisposeReleaseSource.TrySetResult();

    public void BorrowedImageView(
        long sequenceNumber,
        int width,
        int height,
        int strideBytes)
    {
        _borrowedImageViews.Add(new(sequenceNumber, width, height, strideBytes));
        _callbackEvents.Add(new(
            sequenceNumber,
            VideoProbeCallbackKind.BorrowedImageView));
    }

    public void BeforeDetect(long sequenceNumber)
    {
        int borrowedCount = _borrowedImageViews.Count(
            item => item.SequenceNumber == sequenceNumber);
        if (borrowedCount != 1)
        {
            throw new InvalidOperationException(
                $"Test assertion failed: BeforeDetect for sequence {sequenceNumber} " +
                $"requires exactly one borrowed image view, but found {borrowedCount}.");
        }
        _callbackEvents.Add(new(sequenceNumber, VideoProbeCallbackKind.BeforeDetect));

        if (sequenceNumber != _blockBeforeSequence)
            return;
        BeforeSource.TrySetResult();
        BeforeReleaseSource.Task.GetAwaiter().GetResult();
    }

    public void AfterDetect(long sequenceNumber)
    {
        _callbackEvents.Add(new(sequenceNumber, VideoProbeCallbackKind.AfterDetect));
        if (sequenceNumber != _blockAfterSequence)
            return;
        AfterSource.TrySetResult();
        AfterReleaseSource.Task.GetAwaiter().GetResult();
    }

    public void BeforeActiveFrameDispose(long sequenceNumber)
    {
        if (sequenceNumber != _blockBeforeActiveFrameDisposeSequence)
            return;
        ActiveFrameDisposeSource.TrySetResult();
        ActiveFrameDisposeReleaseSource.Task.GetAwaiter().GetResult();
    }
}

internal readonly record struct BorrowedVideoImageView(
    long SequenceNumber,
    int Width,
    int Height,
    int StrideBytes);

internal enum VideoProbeCallbackKind
{
    BorrowedImageView,
    BeforeDetect,
    AfterDetect,
}

internal readonly record struct VideoProbeCallbackEvent(
    long SequenceNumber,
    VideoProbeCallbackKind Kind);

internal sealed class ManagedVideoFixture : IDisposable
{
    private readonly string _directory;

    internal ManagedVideoFixture()
    {
        _directory = Path.Combine(
            Path.GetTempPath(),
            "maomi-video-tests-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_directory);
        byte[] onnx = File.ReadAllBytes(Path.Combine(
            AppContext.BaseDirectory,
            "fixtures",
            "yolo_session_fixed.onnx"));
        string digest = Convert.ToHexStringLower(SHA256.HashData(onnx));
        var metadata = new JsonObject
        {
            ["schema"] = "maomi-yolo-onnx-export-v1",
            ["task"] = "detect",
            ["names"] = new JsonArray("person", "car"),
            ["source"] = new JsonObject
            {
                ["name"] = "source.pt",
                ["bytes"] = 123,
                ["sha256"] = new string('f', 64),
            },
            ["onnx"] = new JsonObject
            {
                ["name"] = "tiny.onnx",
                ["bytes"] = onnx.Length,
                ["sha256"] = digest,
                ["inputs"] = new JsonArray(new JsonObject
                {
                    ["name"] = "x",
                    ["shape"] = new JsonArray(1, 3, 640, 640),
                    ["elem_type"] = 1,
                    ["data_type"] = "FLOAT",
                }),
                ["outputs"] = new JsonArray(new JsonObject
                {
                    ["name"] = "y",
                    ["shape"] = new JsonArray(1, 6, 2),
                    ["elem_type"] = 1,
                    ["data_type"] = "FLOAT",
                }),
                ["opsets"] = new JsonArray(new JsonObject
                {
                    ["domain"] = "",
                    ["version"] = 17,
                }),
            },
            ["export"] = new JsonObject
            {
                ["format"] = "onnx",
                ["imgsz"] = new JsonArray(640, 640),
                ["opset"] = 17,
                ["dynamic"] = false,
                ["simplify"] = true,
                ["half"] = false,
                ["end2end"] = false,
                ["device"] = "cpu",
                ["nms"] = false,
                ["precision"] = "fp32",
            },
        };
        File.WriteAllBytes(Path.Combine(_directory, "tiny.onnx"), onnx);
        File.WriteAllText(Path.Combine(_directory, "labels.txt"), "person\ncar\n");
        File.WriteAllText(
            Path.Combine(_directory, "meta.json"),
            metadata.ToJsonString() + "\n");
        Model = YoloRuntime.Load(_directory);
    }

    internal YoloModel Model { get; }

    public void Dispose()
    {
        Model.Dispose();
        Directory.Delete(_directory, recursive: true);
    }
}

internal sealed class SyntheticSourceException : Exception;

internal sealed class SyntheticCancellationCallbackException : Exception;
