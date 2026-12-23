using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.ExceptionServices;
using Maomi.LLM.Image;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Runtime.Models.Vision.Video;

public sealed class YoloVideoSession : IAsyncDisposable
{
    private readonly object _stateGate = new();
    private readonly CancellationTokenSource _lifecycleCancellation = new();
    private readonly YoloVideoStatisticsAccumulator _statistics = new();
    private readonly VideoLatencyWindow _latency = new();
    private readonly IYoloVideoSessionProbe _probe;
    private readonly IYoloVideoPhaseObserver? _phaseObserver;
    private YoloSession? _detectionSession;
    private VideoRunContext? _run;
    private LifecycleState _state;
    private Task? _disposeTask;
    private TaskCompletionSource? _disposeCompletion;

    private YoloVideoSession(
        YoloModel model,
        IYoloVideoSessionProbe probe,
        IYoloDetectionPhaseObserver? detectionObserver = null,
        IYoloVideoPhaseObserver? phaseObserver = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(probe);
        _detectionSession = detectionObserver is null
            ? model.CreateSession()
            : model.CreateSession(detectionObserver);
        _probe = probe;
        _phaseObserver = phaseObserver;
    }

    public static YoloVideoSession Create(YoloModel model) =>
        new(model, NoOpYoloVideoSessionProbe.Instance);

    public YoloVideoStatistics Statistics => _statistics.Snapshot();

    public YoloVideoLatencyStatistics GetLatencyStatistics() => _latency.Snapshot();

    internal bool HasDetectionSessionForTest =>
        Volatile.Read(ref _detectionSession) is not null;

    public async IAsyncEnumerable<YoloVideoEvent> ProcessAsync(
        IYoloVideoSource source,
        YoloVideoOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(source);
        options ??= new YoloVideoOptions();
        VideoRunContext run = BeginProcess(source, options, cancellationToken);
        run.SetProducerTask(ProduceAsync(run));
        Exception? iteratorFailure = null;
        try
        {
            while (true)
            {
                VideoFrameQueueEntry? entry;
                try
                {
                    entry = await run.Queue.DequeueAsync(run.CancellationToken);
                }
                catch (OperationCanceledException) when (IsLifecycleTerminating())
                {
                    break;
                }
                catch (Exception error)
                {
                    iteratorFailure = error;
                    throw;
                }
                if (entry is not VideoFrameQueueEntry item)
                    break;

                if (item.IsFrame)
                {
                    YoloVideoFrameResult? result;
                    try
                    {
                        result = ProcessOne(run, item.Frame!);
                    }
                    catch (OperationCanceledException) when (IsLifecycleTerminating())
                    {
                        break;
                    }
                    catch (Exception error)
                    {
                        iteratorFailure = error;
                        throw;
                    }
                    if (result is not null)
                    {
                        _latency.Add(result.QueueDelay, result.ProcessingDuration,
                            Stopwatch.GetElapsedTime(result.Frame.MonotonicArrivalTicks));
                        yield return YoloVideoEvent.FromFrame(result);
                    }
                }
                else
                {
                    yield return YoloVideoEvent.FromTransition(item.Transition!.Value);
                }
            }
        }
        finally
        {
            ExceptionDispatchInfo? teardownFailure = null;
            try
            {
                run.Cancel();
                await run.GetTeardownTask();
            }
            catch (Exception error)
            {
                teardownFailure = ExceptionDispatchInfo.Capture(error);
            }

            PublishTerminal(iteratorFailure is not null || teardownFailure is not null);
            if (iteratorFailure is null)
                teardownFailure?.Throw();
        }
    }

    public ValueTask DisposeAsync()
    {
        Task task;
        lock (_stateGate)
        {
            if (_disposeTask is Task existing)
                return new ValueTask(existing);

            if (_state > LifecycleState.Faulted)
                throw new InvalidOperationException("The video session disposal state is inconsistent.");
            _state = LifecycleState.Disposing;
            var completion = new TaskCompletionSource(
                TaskCreationOptions.RunContinuationsAsynchronously);
            _disposeCompletion = completion;
            _disposeTask = completion.Task;
            task = completion.Task;
        }

        _ = CompleteDisposalAsync();
        return new ValueTask(task);
    }

    internal static YoloVideoSession Create(
        YoloModel model,
        IYoloVideoSessionProbe probe) => new(model, probe);

    internal static YoloVideoSession Create(
        YoloModel model,
        IYoloDetectionPhaseObserver detectionObserver,
        IYoloVideoPhaseObserver phaseObserver) =>
        new(model, NoOpYoloVideoSessionProbe.Instance, detectionObserver, phaseObserver);

    private VideoRunContext BeginProcess(
        IYoloVideoSource source,
        YoloVideoOptions options,
        CancellationToken cancellationToken)
    {
        lock (_stateGate)
        {
            if (_state != LifecycleState.Ready)
                throw new InvalidOperationException("The YOLO video session is one-shot.");
            _state = LifecycleState.Processing;
        }

        try
        {
            options.Validate();
            YoloVideoSourceInfo sourceInfo = source.Info ?? throw ContractViolation();
            long reservation = source is IDecodedVideoSource
                ? sourceInfo.Geometry.PixelExtentBytes
                : sourceInfo.MaximumFrameBytes;
            if (reservation <= 0 || reservation > sourceInfo.MaximumFrameBytes ||
                reservation > options.MaximumOwnedBytes)
            {
                throw new ArgumentException(
                    "The source maximum frame size must be positive and within the owned byte cap.",
                    nameof(source));
            }

            var run = new VideoRunContext(
                source,
                sourceInfo,
                reservation,
                options,
                _statistics,
                _lifecycleCancellation.Token,
                cancellationToken);
            lock (_stateGate)
            {
                if (_state != LifecycleState.Processing)
                    throw new ObjectDisposedException(nameof(YoloVideoSession));
                _run = run;
            }
            return run;
        }
        catch
        {
            PublishTerminal(faulted: true);
            throw;
        }
    }

    private async Task ProduceAsync(VideoRunContext run)
    {
        ExceptionDispatchInfo? producerFailure = null;
        IDecodedVideoSource? decoded = run.Source as IDecodedVideoSource;
        YoloVideoFrame? handoff = null;
        try
        {
            while (true)
            {
                YoloVideoReadResult? result;
                if (decoded is not null)
                {
                    result = await decoded.ReadAsync(run, run.CancellationToken).ConfigureAwait(false);
                }
                else
                {
                    await run.Queue.ReserveReadAsync(run.CancellationToken);
                    run.HasReadReservation = true;
                    result = await run.Source.ReadAsync(run.CancellationToken);
                }
                if (result is null)
                    throw ContractViolation();
                handoff = result.Frame;

                switch (result.Kind)
                {
                    case YoloVideoReadKind.Frame:
                        if (handoff is null || result.Transition is not null)
                            throw ContractViolation();
                        ValidateFrame(run, handoff);
                        run.Queue.ExchangeReadReservation(handoff);
                        run.HasReadReservation = false;
                        run.Queue.Statistics.Increment(YoloVideoStatistic.FramesRead);
                        ValidateSequenceAndEpoch(run, handoff.Info);
                        if (IsFrameTooOld(run.Options, handoff.Info))
                        {
                            YoloVideoFrame skipped = handoff;
                            handoff = null;
                            run.Queue.ReleaseOwnedFrame(skipped);
                            run.Statistics.Increment(YoloVideoStatistic.FramesDroppedByAge);
                            continue;
                        }

                        bool selected = run.Sampler.Select(handoff.Info);
                        if (selected)
                        {
                            run.Statistics.Increment(YoloVideoStatistic.FramesSelected);
                            run.Queue.EnqueueReservedFrame(handoff);
                            handoff = null;
                        }
                        else
                        {
                            YoloVideoFrame skipped = handoff;
                            handoff = null;
                            run.Queue.ReleaseOwnedFrame(skipped);
                            run.Statistics.Increment(YoloVideoStatistic.FramesDroppedByRate);
                        }
                        break;

                    case YoloVideoReadKind.Connected:
                    case YoloVideoReadKind.Reconnecting:
                    case YoloVideoReadKind.Reconnected:
                        if (result.Frame is not null ||
                            result.Transition is not YoloVideoSourceTransition transition ||
                            transition.Kind != result.Kind)
                            throw ContractViolation();
                        if (run.HasReadReservation)
                        {
                            run.HasReadReservation = false;
                            run.Queue.RefundReadReservation();
                        }
                        await run.Queue.WaitForTransitionCapacityAsync(run.CancellationToken)
                            .ConfigureAwait(false);
                        HandleTransition(run, transition);
                        break;

                    case YoloVideoReadKind.EndOfStream:
                        if (result.Frame is not null || result.Transition is not null)
                            throw ContractViolation();
                        if (run.HasReadReservation)
                        {
                            run.HasReadReservation = false;
                            run.Queue.RefundReadReservation();
                        }
                        ValidateEndOfStream(run);
                        return;

                    default:
                        throw ContractViolation();
                }

                await Task.Yield();
            }
        }
        catch (Exception error)
        {
            if (error is not OperationCanceledException ||
                (!run.IsTeardownCancellationRequested && !IsLifecycleTerminating()))
            {
                producerFailure = ExceptionDispatchInfo.Capture(error);
                if (error is YoloVideoSourceException sourceError &&
                    sourceError.Error == YoloVideoSourceError.DecodeError)
                    run.Statistics.Increment(YoloVideoStatistic.DecodeFailures);
            }
        }
        finally
        {
            ExceptionDispatchInfo? cleanupFailure = null;
            if (handoff is not null)
            {
                try
                {
                    if (run.HasReadReservation)
                    {
                        run.HasReadReservation = false;
                        run.Queue.RejectReservedFrame(handoff);
                    }
                    else
                    {
                        run.Queue.ReleaseOwnedFrame(handoff);
                    }
                }
                catch (Exception error)
                {
                    cleanupFailure = ExceptionDispatchInfo.Capture(error);
                }
            }

            if (run.HasReadReservation)
            {
                try { run.Queue.RefundReadReservation(); }
                catch (Exception error) { cleanupFailure ??= ExceptionDispatchInfo.Capture(error); }
            }

            if (cleanupFailure is not null)
            {
                run.RecordCleanupFailure(cleanupFailure);
                producerFailure ??= cleanupFailure;
            }
            run.Queue.Complete(producerFailure?.SourceException);
        }

        producerFailure?.Throw();
    }

    private YoloVideoFrameResult? ProcessOne(
        VideoRunContext run,
        YoloVideoFrame frame)
    {
        long sequenceNumber = frame.Info.SequenceNumber;
        long processing = Stopwatch.GetTimestamp();
        TimeSpan queueDelay = Stopwatch.GetElapsedTime(
            frame.Info.MonotonicArrivalTicks,
            Stopwatch.GetTimestamp());
        bool shouldDetect = false;
        try
        {
            run.CancellationToken.ThrowIfCancellationRequested();
            lock (_stateGate)
            {
                if (_state == LifecycleState.Processing &&
                    run.IsActiveEpoch(frame.Info.ConnectionEpoch))
                {
                    shouldDetect = true;
                }
                else if (_state == LifecycleState.Processing &&
                    !run.IsActiveEpoch(frame.Info.ConnectionEpoch))
                {
                    run.Statistics.Increment(YoloVideoStatistic.FramesDroppedByReconnect);
                }
            }

            if (!shouldDetect)
                return null;
            if (IsFrameTooOld(run.Options, frame.Info))
            {
                run.Statistics.Increment(YoloVideoStatistic.FramesDroppedByAge);
                return null;
            }

            run.CancellationToken.ThrowIfCancellationRequested();
            long borrowedStarted = _phaseObserver is null ? 0 : Stopwatch.GetTimestamp();
            ImageView view = frame.GetImageView();
            _probe.BorrowedImageView(
                sequenceNumber, view.Width, view.Height, view.StrideBytes);
            _probe.BeforeDetect(sequenceNumber);
            run.CancellationToken.ThrowIfCancellationRequested();
            lock (_stateGate)
            {
                if (_state != LifecycleState.Processing ||
                    !run.IsActiveEpoch(frame.Info.ConnectionEpoch))
                {
                    if (_state == LifecycleState.Processing)
                        run.Statistics.Increment(YoloVideoStatistic.FramesDroppedByReconnect);
                    return null;
                }
            }
            var image = new YoloImage(
                view.Pixels,
                view.Width,
                view.Height,
                view.StrideBytes);
            TimeSpan borrowedElapsed = _phaseObserver is null
                ? default
                : Stopwatch.GetElapsedTime(borrowedStarted, Stopwatch.GetTimestamp());
            long detect = Stopwatch.GetTimestamp();
            YoloBox[] boxes = _detectionSession?.Detect(
                in image,
                run.SourceInfo.Geometry.DecodedWidth,
                run.SourceInfo.Geometry.DecodedHeight,
                run.Options.Detection,
                run.CancellationToken) ??
                throw new ObjectDisposedException(nameof(YoloVideoSession));
            TimeSpan detectElapsed = Stopwatch.GetElapsedTime(detect);
            run.Statistics.InferenceCompleted();
            if (_phaseObserver is IYoloVideoPhaseObserver phaseObserver)
            {
                phaseObserver.QueueWaitAndAgeAccounted(sequenceNumber, queueDelay);
                phaseObserver.BorrowedImageViewCompleted(sequenceNumber, borrowedElapsed);
            }
            _probe.AfterDetect(sequenceNumber);
            run.CancellationToken.ThrowIfCancellationRequested();

            for (int index = 0; index < boxes.Length; index++)
            {
                run.CancellationToken.ThrowIfCancellationRequested();
                boxes[index] = VideoCoordinateMapper.ToDisplay(boxes[index], run.SourceInfo.Geometry);
            }

            YoloVideoFrameResult result;
            lock (_stateGate)
            {
                if (_state != LifecycleState.Processing)
                    return null;
                if (!run.IsActiveEpoch(frame.Info.ConnectionEpoch))
                {
                    run.Statistics.Increment(YoloVideoStatistic.FramesDroppedByReconnect);
                    return null;
                }

                run.Statistics.Increment(YoloVideoStatistic.FramesProcessed);
                result = new YoloVideoFrameResult(
                    frame.Info with { Geometry = run.SourceInfo.Geometry },
                    boxes,
                    queueDelay,
                    Stopwatch.GetElapsedTime(processing),
                    detectElapsed,
                    run.Statistics.DroppedTotal());
            }
            return result;
        }
        finally
        {
            try
            {
                _probe.BeforeActiveFrameDispose(sequenceNumber);
            }
            finally
            {
                run.Queue.ReleaseActiveFrame(frame);
            }
        }
    }

    private void HandleTransition(
        VideoRunContext run,
        YoloVideoSourceTransition transition)
    {
        lock (_stateGate)
        {
            if (_state != LifecycleState.Processing)
                return;
            switch (transition.Kind)
            {
                case YoloVideoReadKind.Connected:
                    if (run.ConnectedSeen || run.LastSequenceNumber != 0 ||
                        transition.ConnectionEpoch != 0 ||
                        transition.Attempt != 0 ||
                        transition.Reason != YoloVideoReconnectReason.None ||
                        transition.RetryDelay != TimeSpan.Zero ||
                        run.ActiveEpoch != 0 || run.EpochValid ||
                        run.ReconnectAttempt != 0)
                        throw ContractViolation();
                    run.ConnectedSeen = true;
                    run.EpochValid = true;
                    break;

                case YoloVideoReadKind.Reconnecting:
                    if (run.Options.Mode != YoloVideoMode.Live ||
                        !run.ConnectedSeen ||
                        transition.ConnectionEpoch != run.ActiveEpoch ||
                        run.ReconnectAttempt == int.MaxValue ||
                        transition.Attempt != run.ReconnectAttempt + 1 ||
                        transition.Reason is not (
                            YoloVideoReconnectReason.NetworkIo or
                            YoloVideoReconnectReason.ReadTimeout or
                            YoloVideoReconnectReason.OpenTimeout or
                            YoloVideoReconnectReason.EndOfStream) ||
                        transition.RetryDelay < TimeSpan.Zero)
                        throw ContractViolation();
                    run.EpochValid = false;
                    run.ReconnectAttempt = transition.Attempt;
                    run.ResetSampler();
                    int dropped = run.Queue.DiscardEpochFrames(run.ActiveEpoch);
                    run.Statistics.AddDroppedReconnect(dropped);
                    run.Statistics.ReconnectAttempted();
                    break;

                case YoloVideoReadKind.Reconnected:
                    if (run.Options.Mode != YoloVideoMode.Live ||
                        !run.ConnectedSeen || run.EpochValid ||
                        run.ActiveEpoch == long.MaxValue ||
                        transition.ConnectionEpoch != run.ActiveEpoch + 1 ||
                        transition.Attempt != run.ReconnectAttempt ||
                        transition.Attempt < 1 ||
                        transition.Reason != YoloVideoReconnectReason.None ||
                        transition.RetryDelay != TimeSpan.Zero)
                        throw ContractViolation();
                    run.ActiveEpoch = transition.ConnectionEpoch;
                    run.EpochValid = true;
                    run.ResetSampler();
                    run.Statistics.Reconnected();
                    break;

                default:
                    throw ContractViolation();
            }

            run.Queue.EnqueueTransition(transition);
        }
    }

    private static void ValidateFrame(VideoRunContext run, YoloVideoFrame frame)
    {
        try
        {
            long extent = frame.Info.Geometry.PixelExtentBytes;
            if (frame.Length != extent ||
                frame.Pixels.Length != frame.Length ||
                frame.Length <= 0 ||
                frame.Length > run.SourceInfo.MaximumFrameBytes ||
                frame.Length > run.Options.MaximumOwnedBytes)
                throw ContractViolation();
            if (frame.Info.Geometry != run.ReservedGeometry)
                throw new YoloVideoSourceException(
                    YoloVideoSourceError.UnsupportedFormatChange,
                    false);
        }
        catch (YoloVideoSourceException)
        {
            throw;
        }
        catch (Exception error) when (error is ArgumentException or ArithmeticException)
        {
            throw ContractViolation(error);
        }
    }

    private void ValidateSequenceAndEpoch(
        VideoRunContext run,
        in YoloVideoFrameInfo info)
    {
        lock (_stateGate)
        {
            if (!run.ConnectedSeen ||
                info.SequenceNumber <= run.LastSequenceNumber ||
                info.ConnectionEpoch != run.ActiveEpoch ||
                !run.EpochValid)
                throw ContractViolation();
            run.LastSequenceNumber = info.SequenceNumber;
            run.ReconnectAttempt = 0;
        }
    }

    private void ValidateEndOfStream(VideoRunContext run)
    {
        lock (_stateGate)
        {
            if (_state != LifecycleState.Processing)
                return;
            if (!run.ConnectedSeen ||
                !run.EpochValid)
                throw ContractViolation();
        }
    }

    private static bool IsFrameTooOld(
        YoloVideoOptions options,
        in YoloVideoFrameInfo info)
    {
        if (options.Mode != YoloVideoMode.Live)
            return false;
        TimeSpan age = Stopwatch.GetElapsedTime(
            info.MonotonicArrivalTicks,
            Stopwatch.GetTimestamp());
        return age >= options.MaximumFrameAge;
    }

    private async Task CompleteDisposalAsync()
    {
        ExceptionDispatchInfo? failure = null;
        VideoRunContext? run = null;
        lock (_stateGate)
            run = _run;

        run?.Cancel();
        try
        {
            _lifecycleCancellation.Cancel();
        }
        catch (Exception error)
        {
            ExceptionDispatchInfo cancellationFailure = ExceptionDispatchInfo.Capture(error);
            if (run is null)
                failure = cancellationFailure;
            else
                run.RecordCancellationFailure(cancellationFailure);
        }

        if (run is not null)
        {
            try
            {
                await run.GetTeardownTask();
            }
            catch (Exception error)
            {
                if (run.TeardownCleanupFailure is ExceptionDispatchInfo cleanupError)
                {
                    failure = cleanupError;
                }
                else if (run.TeardownProducerFailure is not ExceptionDispatchInfo producerError ||
                    !ReferenceEquals(producerError.SourceException, error))
                {
                    failure = ExceptionDispatchInfo.Capture(error);
                }
            }

            if (run.TeardownCleanupFailure is ExceptionDispatchInfo cleanupFailure)
                failure = cleanupFailure;
            else if (failure is null &&
                run.TeardownCancellationFailure is ExceptionDispatchInfo cancellationFailure)
            {
                failure = cancellationFailure;
            }
        }

        Exception? recordedCancellation = run?.TeardownCancellationFailure?.SourceException;

        try
        {
            Interlocked.Exchange(ref _detectionSession, null)?.Dispose();
        }
        catch (Exception error)
        {
            if (failure is null ||
                ReferenceEquals(failure.SourceException, recordedCancellation))
            {
                failure = ExceptionDispatchInfo.Capture(error);
            }
        }

        try
        {
            _lifecycleCancellation.Dispose();
        }
        catch (Exception error)
        {
            if (failure is null ||
                ReferenceEquals(failure.SourceException, recordedCancellation))
            {
                failure = ExceptionDispatchInfo.Capture(error);
            }
        }

        lock (_stateGate)
            _state = failure is null ? LifecycleState.Disposed : LifecycleState.DisposeFailed;

        TaskCompletionSource completion;
        lock (_stateGate)
            completion = _disposeCompletion!;
        if (failure is null)
            completion.TrySetResult();
        else
            completion.TrySetException(failure.SourceException);
    }

    private void PublishTerminal(bool faulted)
    {
        lock (_stateGate)
        {
            if (_state == LifecycleState.Processing)
                _state = faulted ? LifecycleState.Faulted : LifecycleState.Completed;
        }
    }

    private bool IsLifecycleTerminating()
    {
        lock (_stateGate)
            return _state >= LifecycleState.Disposing;
    }

    private static YoloVideoSourceException ContractViolation(Exception? inner = null)
    {
        _ = inner;
        return new YoloVideoSourceException(YoloVideoSourceError.ContractViolation, false);
    }

    private enum LifecycleState
    {
        Ready,
        Processing,
        Completed,
        Faulted,
        Disposing,
        Disposed,
        DisposeFailed,
    }

    private sealed class VideoRunContext : IVideoFrameAdmission
    {
        private readonly object _teardownGate = new();
        private readonly TaskCompletionSource<Task> _producerSource =
            new(TaskCreationOptions.RunContinuationsAsynchronously);
        private readonly TaskCompletionSource _cancellationCompletion =
            new(TaskCreationOptions.RunContinuationsAsynchronously);
        private readonly CancellationTokenSource _linkedCancellation;
        private readonly CancellationToken _cancellationToken;
        private ExceptionDispatchInfo? _teardownCleanupFailure;
        private ExceptionDispatchInfo? _teardownCancellationFailure;
        private ExceptionDispatchInfo? _teardownProducerFailure;
        private int _teardownCancellationRequested;
        private Task? _teardownTask;
        private TaskCompletionSource? _teardownCompletion;

        internal VideoRunContext(
            IYoloVideoSource source,
            YoloVideoSourceInfo sourceInfo,
            long reservation,
            YoloVideoOptions options,
            YoloVideoStatisticsAccumulator statistics,
            CancellationToken lifecycleToken,
            CancellationToken callerToken)
        {
            Source = source;
            SourceInfo = sourceInfo;
            ReservedGeometry = sourceInfo.Geometry;
            // At 640 x 640 this reduction has a single non-zero interpolation
            // weight on both axes. A decoder can supply the exact centre pixels.
            RequestedGeometry = sourceInfo.Geometry is { DecodedWidth: 1920, DecodedHeight: 1080 }
                ? sourceInfo.Geometry with { DecodedWidth = 640, DecodedHeight = 360, StrideBytes = 1920 }
                : sourceInfo.Geometry;
            Options = options;
            Statistics = statistics;
            _linkedCancellation = CancellationTokenSource.CreateLinkedTokenSource(
                lifecycleToken,
                callerToken);
            _cancellationToken = _linkedCancellation.Token;
            Queue = new VideoFrameQueue(options, reservation, statistics);
            Sampler = VideoFrameSampler.Create(options.TargetFramesPerSecond);
        }

        internal bool HasReadReservation { get; set; }

        public bool SkipPresentationFrame(in YoloVideoFrameInfo info)
        {
            if (!Sampler.TrySkipPresentation(info))
                return false;
            // Only the producer advances sequence numbers and connection epochs.
            if (!EpochValid || info.ConnectionEpoch != ActiveEpoch ||
                info.SequenceNumber <= LastSequenceNumber)
                throw ContractViolation();
            LastSequenceNumber = info.SequenceNumber;
            ReconnectAttempt = 0;
            Statistics.Increment(YoloVideoStatistic.FramesRead);
            Statistics.Increment(YoloVideoStatistic.FramesDroppedByRate);
            return true;
        }

        public YoloVideoGeometry RequestedGeometry { get; }
        internal YoloVideoGeometry ReservedGeometry { get; private set; }

        public async ValueTask ReserveAsync(YoloVideoGeometry geometry, CancellationToken sourceDisposal)
        {
            if (geometry != SourceInfo.Geometry && geometry != RequestedGeometry)
                throw ContractViolation();
            await Queue.ReserveReadAsync(CancellationToken, sourceDisposal, decoded: true,
                decodedBytes: geometry.PixelExtentBytes).ConfigureAwait(false);
            ReservedGeometry = geometry;
            HasReadReservation = true;
        }

        internal IYoloVideoSource Source { get; }
        internal YoloVideoSourceInfo SourceInfo { get; }
        internal YoloVideoOptions Options { get; }
        internal YoloVideoStatisticsAccumulator Statistics { get; }
        internal VideoFrameQueue Queue { get; }
        internal CancellationToken CancellationToken => _cancellationToken;
        internal long ActiveEpoch { get; set; }
        internal bool EpochValid { get; set; }
        internal bool ConnectedSeen { get; set; }
        internal long LastSequenceNumber { get; set; }
        internal int ReconnectAttempt { get; set; }
        internal VideoFrameSampler Sampler { get; set; }
        internal bool IsTeardownCancellationRequested =>
            Volatile.Read(ref _teardownCancellationRequested) != 0;
        internal ExceptionDispatchInfo? TeardownCleanupFailure
        {
            get
            {
                lock (_teardownGate)
                    return _teardownCleanupFailure;
            }
        }
        internal ExceptionDispatchInfo? TeardownCancellationFailure
        {
            get
            {
                lock (_teardownGate)
                    return _teardownCancellationFailure;
            }
        }
        internal ExceptionDispatchInfo? TeardownProducerFailure
        {
            get
            {
                lock (_teardownGate)
                    return _teardownProducerFailure;
            }
        }

        internal bool IsActiveEpoch(long epoch) => EpochValid && ActiveEpoch == epoch;

        internal void ResetSampler() => Sampler = Sampler.CreateEpochSampler();

        internal void RecordCleanupFailure(ExceptionDispatchInfo failure)
        {
            lock (_teardownGate)
                _teardownCleanupFailure ??= failure;
        }

        internal void RecordCancellationFailure(ExceptionDispatchInfo failure)
        {
            lock (_teardownGate)
                _teardownCancellationFailure ??= failure;
        }

        internal void SetProducerTask(Task task) => _producerSource.TrySetResult(task);

        internal void Cancel()
        {
            if (Interlocked.Exchange(ref _teardownCancellationRequested, 1) != 0)
                return;
            try
            {
                _linkedCancellation.Cancel();
            }
            catch (Exception error)
            {
                RecordCancellationFailure(ExceptionDispatchInfo.Capture(error));
            }
            finally
            {
                _cancellationCompletion.TrySetResult();
            }
        }

        internal Task GetTeardownTask()
        {
            Task task;
            lock (_teardownGate)
            {
                if (_teardownTask is Task existing)
                    return existing;
                var completion = new TaskCompletionSource(
                    TaskCreationOptions.RunContinuationsAsynchronously);
                _teardownCompletion = completion;
                _teardownTask = completion.Task;
                task = completion.Task;
            }
            _ = CompleteTeardownAsync();
            return task;
        }

        private async Task CompleteTeardownAsync()
        {
            ExceptionDispatchInfo? producerFailure = null;
            Cancel();
            await _cancellationCompletion.Task;
            try
            {
                Task producer = await _producerSource.Task;
                await producer;
            }
            catch (Exception error)
            {
                producerFailure = ExceptionDispatchInfo.Capture(error);
            }

            try
            {
                await Queue.WaitForActiveFramesAsync();
            }
            catch (Exception error)
            {
                RecordCleanupFailure(ExceptionDispatchInfo.Capture(error));
            }

            try
            {
                Queue.Drain();
            }
            catch (Exception error)
            {
                RecordCleanupFailure(ExceptionDispatchInfo.Capture(error));
            }

            try
            {
                Queue.AssertEmpty();
            }
            catch (Exception error)
            {
                RecordCleanupFailure(ExceptionDispatchInfo.Capture(error));
            }

            try
            {
                _linkedCancellation.Dispose();
            }
            catch (Exception error)
            {
                RecordCleanupFailure(ExceptionDispatchInfo.Capture(error));
            }
            TaskCompletionSource completion = _teardownCompletion!;
            ExceptionDispatchInfo? failure;
            lock (_teardownGate)
            {
                _teardownProducerFailure = producerFailure;
                failure = producerFailure ??
                    _teardownCleanupFailure ??
                    _teardownCancellationFailure;
            }
            if (failure is null)
                completion.TrySetResult();
            else
                completion.TrySetException(failure.SourceException);
        }
    }
}

public static class YoloVideoModelExtensions
{
    public static YoloVideoSession CreateVideoSession(this YoloModel model) =>
        YoloVideoSession.Create(model);
}

internal interface IYoloVideoSessionProbe
{
    void BorrowedImageView(long sequenceNumber, int width, int height, int strideBytes);
    void BeforeDetect(long sequenceNumber);
    void AfterDetect(long sequenceNumber);
    void BeforeActiveFrameDispose(long sequenceNumber);
}

internal interface IYoloVideoPhaseObserver
{
    void QueueWaitAndAgeAccounted(long sequenceNumber, TimeSpan elapsed);

    void BorrowedImageViewCompleted(long sequenceNumber, TimeSpan elapsed);
}

internal sealed class NoOpYoloVideoSessionProbe : IYoloVideoSessionProbe
{
    internal static NoOpYoloVideoSessionProbe Instance { get; } = new();

    public void BorrowedImageView(
        long sequenceNumber,
        int width,
        int height,
        int strideBytes)
    {
    }

    public void BeforeDetect(long sequenceNumber)
    {
    }

    public void AfterDetect(long sequenceNumber)
    {
    }

    public void BeforeActiveFrameDispose(long sequenceNumber)
    {
    }
}
