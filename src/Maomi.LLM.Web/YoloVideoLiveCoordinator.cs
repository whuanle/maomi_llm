using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Video.FFmpeg;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Web;

internal enum YoloVideoLiveStartStatus
{
    Started,
    InvalidRequest,
    NotFound,
    ModelUnavailable,
    CapacityExceeded,
}

internal readonly record struct YoloVideoLiveStartResult(
    YoloVideoLiveStartStatus Status,
    YoloVideoStreamJob? Job);

internal enum YoloVideoLiveStopStatus
{
    Completed,
    Accepted,
    NotFound,
}

internal readonly record struct YoloVideoLiveStopResult(
    YoloVideoLiveStopStatus Status,
    YoloVideoStreamJob? Job);

internal enum YoloVideoLiveTrigger
{
    None,
    Stop,
    Limit,
    Cancel,
    Failed,
}

internal readonly record struct YoloVideoLiveLimits(
    int MaximumActiveJobs,
    long MaximumProcessedFrames,
    TimeSpan MaximumDuration)
{
    internal static YoloVideoLiveLimits Production { get; } = new(
        2,
        108_000,
        TimeSpan.FromHours(1));
}

internal readonly record struct YoloVideoLiveLifecycleOptions(
    TimeSpan StopDeadline,
    TimeSpan TerminalRetention,
    int MaximumTerminalJobs,
    int MaximumSubscribersPerJob,
    int MaximumSubscribers,
    TimeSpan SseKeepaliveInterval)
{
    internal static YoloVideoLiveLifecycleOptions Production { get; } = new(
        TimeSpan.FromSeconds(15),
        TimeSpan.FromMinutes(15),
        1_000,
        8,
        16,
        TimeSpan.FromSeconds(15));
}

internal readonly record struct YoloVideoLiveStateObservation(
    YoloVideoJobState State,
    long ConnectionEpoch,
    int ReconnectAttempt,
    DateTimeOffset ObservedAt);

internal sealed class YoloVideoLiveCoordinator : IHostedService, IDisposable
{
    private readonly YoloModelService _models;
    private readonly YoloVideoSourceConfigurationLoader _loader;
    private readonly IYoloVideoLiveRunner _runner;
    private readonly IHostApplicationLifetime _lifetime;
    private readonly TimeProvider _timeProvider;
    private readonly YoloVideoLiveLimits _limits;
    private readonly YoloVideoLiveLifecycleOptions _lifecycle;
    private readonly object _gate = new();
    private readonly Dictionary<string, YoloVideoSourceConfiguration> _sources =
        new(StringComparer.Ordinal);
    private readonly Dictionary<string, Job> _jobs = new(StringComparer.Ordinal);
    private readonly List<string> _jobOrder = [];
    private readonly Queue<string> _terminalOrder = new();
    private bool _accepting;
    private int _activeJobs;
    private int _pendingAdmissions;
    private int _subscribers;
    private ITimer? _retentionTimer;
    private bool _disposed;

    public YoloVideoLiveCoordinator(
        YoloModelService models,
        YoloVideoSourceConfigurationLoader loader,
        IYoloVideoLiveRunner runner,
        IHostApplicationLifetime lifetime)
        : this(
            models,
            loader,
            runner,
            lifetime,
            TimeProvider.System,
            YoloVideoLiveLimits.Production,
            YoloVideoLiveLifecycleOptions.Production)
    {
    }

    internal YoloVideoLiveCoordinator(
        YoloModelService models,
        YoloVideoSourceConfigurationLoader loader,
        IYoloVideoLiveRunner runner,
        IHostApplicationLifetime lifetime,
        TimeProvider timeProvider,
        YoloVideoLiveLimits limits)
        : this(
            models,
            loader,
            runner,
            lifetime,
            timeProvider,
            limits,
            YoloVideoLiveLifecycleOptions.Production)
    {
    }

    internal YoloVideoLiveCoordinator(
        YoloModelService models,
        YoloVideoSourceConfigurationLoader loader,
        IYoloVideoLiveRunner runner,
        IHostApplicationLifetime lifetime,
        TimeProvider timeProvider,
        YoloVideoLiveLimits limits,
        YoloVideoLiveLifecycleOptions lifecycle)
    {
        ArgumentNullException.ThrowIfNull(models);
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentNullException.ThrowIfNull(runner);
        ArgumentNullException.ThrowIfNull(lifetime);
        ArgumentNullException.ThrowIfNull(timeProvider);
        if (limits.MaximumActiveJobs <= 0 || limits.MaximumProcessedFrames <= 0 ||
            limits.MaximumDuration <= TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(limits));
        if (lifecycle.StopDeadline < TimeSpan.Zero ||
            lifecycle.TerminalRetention <= TimeSpan.Zero ||
            lifecycle.MaximumTerminalJobs <= 0 ||
            lifecycle.MaximumSubscribersPerJob <= 0 ||
            lifecycle.MaximumSubscribers <= 0 ||
            lifecycle.SseKeepaliveInterval <= TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(lifecycle));

        _models = models;
        _loader = loader;
        _runner = runner;
        _lifetime = lifetime;
        _timeProvider = timeProvider;
        _limits = limits;
        _lifecycle = lifecycle;
    }

    internal int ActiveJobCount
    {
        get
        {
            lock (_gate)
                return _activeJobs;
        }
    }

    internal int MaximumActiveJobs => _limits.MaximumActiveJobs;
    internal int SubscriberCount
    {
        get
        {
            lock (_gate)
                return _subscribers;
        }
    }
    internal TimeProvider TimeProvider => _timeProvider;
    internal TimeSpan SseKeepaliveInterval => _lifecycle.SseKeepaliveInterval;

    public Task StartAsync(CancellationToken cancellationToken)
    {
        IReadOnlyList<YoloVideoSourceConfiguration> configurations = _loader.Load();
        lock (_gate)
        {
            if (_accepting)
                return Task.CompletedTask;
            foreach (YoloVideoSourceConfiguration source in configurations)
            {
                if (_sources.ContainsKey(source.Id) ||
                    _models.GetAvailability(source.Model) != YoloModelAvailability.Available)
                    throw new InvalidOperationException(
                        "YOLO video source configuration references an unavailable model or duplicate source.");
                _sources.Add(source.Id, source);
            }
            _accepting = true;
        }
        return Task.CompletedTask;
    }

    public async Task StopAsync(CancellationToken cancellationToken)
    {
        Task[] workers;
        CancellationTokenSource[] cancellations;
        lock (_gate)
        {
            _accepting = false;
            var workerList = new List<Task>();
            var cancellationList = new List<CancellationTokenSource>();
            foreach (Job job in _jobs.Values)
            {
                if (job.TerminalAt is not null || job.Worker is null || job.Cancellation is null)
                    continue;
                TrySetTriggerCore(job, YoloVideoLiveTrigger.Cancel);
                workerList.Add(job.Worker);
                cancellationList.Add(job.Cancellation);
            }
            workers = [.. workerList];
            cancellations = [.. cancellationList];
        }

        foreach (CancellationTokenSource cancellation in cancellations)
        {
            try
            {
                cancellation.Cancel();
            }
            catch (ObjectDisposedException)
            {
            }
        }
        if (workers.Length != 0)
            await Task.WhenAll(workers).ConfigureAwait(false);
    }

    internal async ValueTask<YoloVideoLiveStartResult> StartJobAsync(
        YoloVideoStreamStartRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (string.IsNullOrWhiteSpace(request.SourceId) || request.SourceId.Length > 128)
            return new(YoloVideoLiveStartStatus.InvalidRequest, null);

        YoloVideoSourceConfiguration source;
        lock (_gate)
        {
            if (!_accepting)
                return new(YoloVideoLiveStartStatus.ModelUnavailable, null);
            if (!_sources.TryGetValue(request.SourceId, out source!))
                return new(YoloVideoLiveStartStatus.NotFound, null);
            if (_activeJobs + _pendingAdmissions >= _limits.MaximumActiveJobs)
                return new(YoloVideoLiveStartStatus.CapacityExceeded, null);
            _pendingAdmissions++;
        }

        YoloModelLease? lease = null;
        bool admissionReserved = true;
        try
        {
            YoloModelLeaseResult leaseResult = await _models.TryAcquireAsync(
                source.Model,
                cancellationToken).ConfigureAwait(false);
            if (leaseResult.Lease is null)
            {
                return new(
                    leaseResult.Status switch
                    {
                        YoloModelLeaseStatus.NotFound => YoloVideoLiveStartStatus.NotFound,
                        YoloModelLeaseStatus.Busy => YoloVideoLiveStartStatus.CapacityExceeded,
                        _ => YoloVideoLiveStartStatus.ModelUnavailable,
                    },
                    null);
            }
            lease = leaseResult.Lease;

            lock (_gate)
            {
                _pendingAdmissions--;
                admissionReserved = false;
                if (!_accepting)
                    return new(YoloVideoLiveStartStatus.ModelUnavailable, null);

                string jobId = CreateJobId();
                DateTimeOffset queuedAt = _timeProvider.GetUtcNow();
                var job = new Job(
                    jobId,
                    source,
                    lease,
                    queuedAt,
                    _limits.MaximumDuration,
                    _timeProvider);
                job.LimitExpired = () => ExpireLimit(job);
                lease = null;
                _jobs.Add(jobId, job);
                _jobOrder.Add(jobId);
                _activeJobs++;
                RecordStateCore(job);
                job.Worker = RunWorkerAsync(job);
                return new(YoloVideoLiveStartStatus.Started, SnapshotCore(job));
            }
        }
        finally
        {
            if (admissionReserved)
            {
                lock (_gate)
                    _pendingAdmissions--;
            }
            lease?.Dispose();
        }
    }

    internal YoloVideoStreamListResponse ListJobs()
    {
        lock (_gate)
        {
            YoloVideoStreamJob[] jobs = _jobOrder
                .Select(id => SnapshotCore(_jobs[id]))
                .ToArray();
            return new YoloVideoStreamListResponse(jobs);
        }
    }

    internal YoloVideoStreamJob? GetJob(string jobId)
    {
        lock (_gate)
            return _jobs.TryGetValue(jobId, out Job? job) ? SnapshotCore(job) : null;
    }

    internal YoloVideoLiveStateObservation[] GetStateHistory(string jobId)
    {
        lock (_gate)
            return _jobs.TryGetValue(jobId, out Job? job)
                ? [.. job.StateHistory]
                : [];
    }

    internal async ValueTask<YoloVideoLiveStopResult> StopJobAsync(
        string jobId,
        CancellationToken cancellationToken)
    {
        Task completion;
        CancellationTokenSource? cancellation = null;
        lock (_gate)
        {
            if (!_jobs.TryGetValue(jobId, out Job? job))
                return new(YoloVideoLiveStopStatus.NotFound, null);
            if (job.TerminalAt is not null)
                return new(YoloVideoLiveStopStatus.Completed, SnapshotCore(job));
            if (job.State == YoloVideoJobState.StopDeadlineExceeded)
                return new(YoloVideoLiveStopStatus.Accepted, SnapshotCore(job));

            if (TrySetTriggerCore(job, YoloVideoLiveTrigger.Stop))
                cancellation = job.Cancellation;
            completion = job.Completion.Task;
        }

        try
        {
            cancellation?.Cancel();
        }
        catch (ObjectDisposedException)
        {
        }

        try
        {
            await completion.WaitAsync(
                _lifecycle.StopDeadline,
                _timeProvider,
                cancellationToken).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            lock (_gate)
            {
                if (!_jobs.TryGetValue(jobId, out Job? job))
                    return new(YoloVideoLiveStopStatus.NotFound, null);
                if (job.TerminalAt is not null)
                    return new(YoloVideoLiveStopStatus.Completed, SnapshotCore(job));
                if (job.Trigger == YoloVideoLiveTrigger.Stop &&
                    job.State != YoloVideoJobState.StopDeadlineExceeded)
                {
                    job.State = YoloVideoJobState.StopDeadlineExceeded;
                    RecordStateCore(job);
                }
                return new(YoloVideoLiveStopStatus.Accepted, SnapshotCore(job));
            }
        }

        lock (_gate)
        {
            return _jobs.TryGetValue(jobId, out Job? job) && job.TerminalAt is not null
                ? new(YoloVideoLiveStopStatus.Completed, SnapshotCore(job))
                : new(YoloVideoLiveStopStatus.NotFound, null);
        }
    }

    internal YoloVideoSseAdmission OpenSseSubscription(
        string jobId,
        bool hasCursor,
        string[] cursorValues)
    {
        lock (_gate)
        {
            long? cursor = null;
            if (hasCursor)
            {
                if (cursorValues.Length != 1 ||
                    !TryParseSseCursor(cursorValues[0], out long parsedCursor))
                    return new(YoloVideoSseAdmissionStatus.InvalidCursor, null);
                cursor = parsedCursor;
            }

            if (!_jobs.TryGetValue(jobId, out Job? job))
                return new(YoloVideoSseAdmissionStatus.NotFound, null);
            bool terminal = job.TerminalAt is not null;
            if (cursor is long replayCursor && !job.Sse.IsReplayCursorCurrent(replayCursor))
                return new(YoloVideoSseAdmissionStatus.Gone, null);
            if (!_accepting)
                return new(YoloVideoSseAdmissionStatus.Unavailable, null);

            if (_subscribers >= _lifecycle.MaximumSubscribers)
                return new(YoloVideoSseAdmissionStatus.CapacityExceeded, null);
            _subscribers++;
            if (job.Subscribers.Count >= _lifecycle.MaximumSubscribersPerJob)
            {
                _subscribers--;
                return new(YoloVideoSseAdmissionStatus.CapacityExceeded, null);
            }

            byte[][] initialBytes;
            if (hasCursor)
            {
                initialBytes = job.Sse.ReplayAfter(cursor!.Value);
            }
            else if (terminal)
            {
                byte[] snapshot = job.Sse.TerminalSnapshot ??
                    throw new InvalidOperationException("A terminal live job has no SSE snapshot.");
                initialBytes = [snapshot];
            }
            else
            {
                initialBytes = [StateSnapshotCore(job)];
            }

            var subscription = new YoloVideoSseSubscription(
                job.Id,
                initialBytes,
                terminal);
            job.Subscribers.Add(subscription);
            return new(YoloVideoSseAdmissionStatus.Admitted, subscription);
        }
    }

    internal YoloVideoSseWireEvent[] BeginSseHandoff(
        YoloVideoSseSubscription subscription)
    {
        lock (_gate)
        {
            if (subscription.CapacityReleased ||
                !_jobs.TryGetValue(subscription.JobId, out Job? job) ||
                !job.Subscribers.Contains(subscription))
            {
                subscription.Abort();
                return [];
            }
            return subscription.BeginLive();
        }
    }

    internal void ReleaseSseSubscription(YoloVideoSseSubscription subscription)
    {
        lock (_gate)
            ReleaseSseSubscriptionCore(subscription);
        subscription.Dispose();
    }

    private async Task RunWorkerAsync(Job job)
    {
        await Task.Yield();
        SetStarting(job);
        Exception? failure = null;
        try
        {
            await foreach (YoloVideoEvent @event in _runner.RunAsync(
                job.ModelLease.Model,
                job.Source,
                job.Cancellation.Token).WithCancellation(job.Cancellation.Token))
            {
                job.Cancellation.Token.ThrowIfCancellationRequested();
                if (@event.Frame is { } frame)
                    CommitFrame(job, frame);
                else if (@event.Transition is { } transition)
                    CommitTransition(job, transition);
            }

            job.Cancellation.Token.ThrowIfCancellationRequested();
            failure = new InvalidOperationException("The configured live video source ended without a terminal trigger.");
        }
        catch (OperationCanceledException) when (job.Cancellation.IsCancellationRequested)
        {
        }
        catch (Exception error) when (error is not OutOfMemoryException and not StackOverflowException)
        {
            failure = error;
        }

        await FinalizeAsync(job, failure).ConfigureAwait(false);
    }

    private void SetStarting(Job job)
    {
        lock (_gate)
        {
            if (!IsActiveCore(job) || job.Trigger != YoloVideoLiveTrigger.None)
                return;
            job.State = YoloVideoJobState.Starting;
            RecordStateCore(job);
        }
    }

    private void CommitFrame(Job job, YoloVideoFrameResult frame)
    {
        bool reachedLimit = false;
        lock (_gate)
        {
            if (!IsActiveCore(job) || job.Trigger != YoloVideoLiveTrigger.None)
                return;
            long dropped = Math.Max(job.ObservedDroppedFrames, frame.FramesDroppedBefore);
            job.FramesRead = Math.Max(job.FramesRead, dropped + job.FramesProcessed + 1);
            job.FramesSelected++;
            job.FramesProcessed++;
            job.FramesDroppedByQueue = dropped;
            job.ObservedDroppedFrames = dropped;
            job.PeakOwnedFrames = Math.Max(job.PeakOwnedFrames, 1);
            job.PeakOwnedBytes = Math.Max(
                job.PeakOwnedBytes,
                frame.Frame.Geometry.PixelExtentBytes);
            PublishFrameCore(job, frame);

            if (job.FramesProcessed >= _limits.MaximumProcessedFrames)
            {
                reachedLimit = TrySetTriggerCore(job, YoloVideoLiveTrigger.Limit);
            }
        }
        if (reachedLimit)
            job.Cancellation.Cancel();
    }

    private void CommitTransition(Job job, YoloVideoSourceTransition transition)
    {
        lock (_gate)
        {
            if (!IsActiveCore(job) || job.Trigger != YoloVideoLiveTrigger.None)
                return;

            job.ConnectionEpoch = transition.ConnectionEpoch;
            job.ReconnectAttempt = transition.Attempt;
            switch (transition.Kind)
            {
                case YoloVideoReadKind.Connected:
                case YoloVideoReadKind.Reconnected:
                    job.State = YoloVideoJobState.Running;
                    if (transition.Kind == YoloVideoReadKind.Reconnected)
                        job.Reconnects++;
                    break;
                case YoloVideoReadKind.Reconnecting:
                    job.State = YoloVideoJobState.Reconnecting;
                    job.ReconnectAttempts++;
                    break;
                default:
                    throw new InvalidOperationException("A live worker published an invalid source transition.");
            }
            int? retryDelayMilliseconds = transition.Kind == YoloVideoReadKind.Reconnecting
                ? checked((int)Math.Ceiling(transition.RetryDelay.TotalMilliseconds))
                : null;
            RecordStateCore(job, transition.Reason, retryDelayMilliseconds);
        }
    }

    private void ExpireLimit(Job job)
    {
        bool cancel;
        lock (_gate)
            cancel = TrySetTriggerCore(job, YoloVideoLiveTrigger.Limit);
        if (cancel)
        {
            try
            {
                job.Cancellation.Cancel();
            }
            catch (ObjectDisposedException)
            {
            }
        }
    }

    private Task FinalizeAsync(Job job, Exception? failure)
    {
        lock (_gate)
        {
            if (job.TerminalAt is not null)
                return Task.CompletedTask;

            YoloVideoJobState terminal;
            YoloVideoWebError? error = null;
            if (failure is not null)
            {
                job.Trigger = YoloVideoLiveTrigger.Failed;
                terminal = YoloVideoJobState.Failed;
                error = ToWebError(failure);
            }
            else
            {
                terminal = job.Trigger switch
                {
                    YoloVideoLiveTrigger.Stop => YoloVideoJobState.Stopped,
                    YoloVideoLiveTrigger.Limit => YoloVideoJobState.LimitExceeded,
                    YoloVideoLiveTrigger.Cancel => YoloVideoJobState.Cancelled,
                    _ => YoloVideoJobState.Failed,
                };
                if (terminal == YoloVideoJobState.Failed)
                {
                    job.Trigger = YoloVideoLiveTrigger.Failed;
                    error = new YoloVideoWebError("Failed", false);
                }
            }

            job.State = terminal;
            job.Error = error;
            job.TerminalAt = _timeProvider.GetUtcNow();
            RecordStateHistoryCore(job);
            _activeJobs--;
            YoloModelLease? lease = job.ReleaseLease();
            CancellationTokenSource? cancellation = job.ReleaseCancellation();
            ITimer? timer = job.ReleaseTimer();
            job.Worker = null;
            timer?.Dispose();
            cancellation?.Dispose();
            lease?.Dispose();
            PublishTerminalCore(job);
            _terminalOrder.Enqueue(job.Id);
            PruneTerminalJobsCore(_timeProvider.GetUtcNow());
            job.Completion.TrySetResult();
        }
        return Task.CompletedTask;
    }

    private bool TrySetTriggerCore(Job job, YoloVideoLiveTrigger trigger)
    {
        if (job.Trigger != YoloVideoLiveTrigger.None || job.TerminalAt is not null)
            return false;
        job.Trigger = trigger;
        if (trigger == YoloVideoLiveTrigger.Stop)
        {
            job.State = YoloVideoJobState.Stopping;
            RecordStateCore(job);
        }
        return true;
    }

    private bool IsActiveCore(Job job) =>
        job.TerminalAt is null && _jobs.TryGetValue(job.Id, out Job? current) &&
        ReferenceEquals(current, job);

    private string CreateJobId()
    {
        while (true)
        {
            string id = Guid.NewGuid().ToString("N");
            if (!_jobs.ContainsKey(id))
                return id;
        }
    }

    private YoloVideoStreamJob SnapshotCore(Job job) => new(
        job.Id,
        job.Source.Id,
        job.Source.Model,
        job.State,
        job.ConnectionEpoch,
        job.ReconnectAttempt,
        Statistics(job),
        job.QueuedAt,
        job.TerminalAt,
        job.Error);

    private static YoloVideoWebStatistics Statistics(Job job) => new(
        job.FramesRead,
        job.FramesSelected,
        job.FramesProcessed,
        job.FramesDroppedByRate,
        job.FramesDroppedByQueue,
        job.FramesDroppedByAge,
        job.FramesDroppedByReconnect,
        job.DecodeFailures,
        job.ReconnectAttempts,
        job.Reconnects,
        0,
        0,
        job.PeakOwnedFrames,
        job.PeakOwnedBytes);

    private void RecordStateCore(
        Job job,
        YoloVideoReconnectReason? reason = null,
        int? retryDelayMilliseconds = null)
    {
        job.StateReason = reason;
        job.StateRetryDelayMilliseconds = retryDelayMilliseconds;
        RecordStateHistoryCore(job);
        PublishWireCore(
            job,
            job.Sse.Append(
                "state",
                new YoloVideoSseStateData(
                    job.State,
                    job.ConnectionEpoch,
                    job.ReconnectAttempt,
                    reason,
                    retryDelayMilliseconds),
                WebJson.Default.YoloVideoSseStateData));
    }

    private byte[] StateSnapshotCore(Job job) => YoloVideoSseWriter.Snapshot(
        "state",
        new YoloVideoSseStateData(
            job.State,
            job.ConnectionEpoch,
            job.ReconnectAttempt,
            job.StateReason,
            job.StateRetryDelayMilliseconds),
        WebJson.Default.YoloVideoSseStateData);

    private void RecordStateHistoryCore(Job job) => job.StateHistory.Add(new(
        job.State,
        job.ConnectionEpoch,
        job.ReconnectAttempt,
        _timeProvider.GetUtcNow()));

    private void PublishFrameCore(Job job, YoloVideoFrameResult frame)
    {
        var data = new YoloVideoSseFrameData(
            frame.Frame.SequenceNumber,
            frame.Frame.ConnectionEpoch,
            frame.Frame.PresentationTimestamp?.SecondsFromEpoch,
            frame.Boxes);
        PublishWireCore(
            job,
            job.Sse.Append("frame", data, WebJson.Default.YoloVideoSseFrameData));
    }

    private void PublishTerminalCore(Job job)
    {
        YoloVideoSseWireEvent terminal;
        if (job.Error is null)
        {
            terminal = job.Sse.Append(
                "complete",
                new YoloVideoSseCompleteData(job.State, Statistics(job)),
                WebJson.Default.YoloVideoSseCompleteData,
                terminal: true);
        }
        else
        {
            terminal = job.Sse.Append(
                "error",
                new YoloVideoSseErrorData(job.State, job.Error),
                WebJson.Default.YoloVideoSseErrorData,
                terminal: true);
        }

        PublishWireCore(job, terminal, terminal: true);
    }

    private void PublishWireCore(
        Job job,
        YoloVideoSseWireEvent wireEvent,
        bool terminal = false)
    {
        if (job.Subscribers.Count == 0)
            return;
        foreach (YoloVideoSseSubscription subscription in job.Subscribers.ToArray())
        {
            if (!subscription.TryPublish(wireEvent))
            {
                ReleaseSseSubscriptionCore(subscription, abort: false);
                continue;
            }
            if (terminal)
                subscription.Complete();
        }
    }

    private void ReleaseSseSubscriptionCore(
        YoloVideoSseSubscription subscription,
        bool abort = true)
    {
        if (subscription.CapacityReleased)
            return;
        subscription.CapacityReleased = true;
        if (_jobs.TryGetValue(subscription.JobId, out Job? job))
            job.Subscribers.Remove(subscription);
        _subscribers--;
        if (abort)
            subscription.Abort();
    }

    private void PruneTerminalJobsCore(DateTimeOffset now)
    {
        while (_terminalOrder.TryPeek(out string? oldestId))
        {
            if (!_jobs.TryGetValue(oldestId, out Job? oldest) || oldest.TerminalAt is null)
            {
                _terminalOrder.Dequeue();
                continue;
            }

            bool overCapacity = _terminalOrder.Count > _lifecycle.MaximumTerminalJobs;
            bool expired = now - oldest.TerminalAt.Value >= _lifecycle.TerminalRetention;
            if (!overCapacity && !expired)
                break;

            _terminalOrder.Dequeue();
            EvictTerminalJobCore(oldest);
        }
        ScheduleRetentionTimerCore(now);
    }

    private void EvictTerminalJobCore(Job job)
    {
        if (job.TerminalAt is null ||
            !_jobs.TryGetValue(job.Id, out Job? current) ||
            !ReferenceEquals(job, current))
            return;
        foreach (YoloVideoSseSubscription subscription in job.Subscribers.ToArray())
            ReleaseSseSubscriptionCore(subscription);
        _jobs.Remove(job.Id);
        _jobOrder.Remove(job.Id);
    }

    private void ScheduleRetentionTimerCore(DateTimeOffset now)
    {
        if (_disposed)
            return;
        if (!_terminalOrder.TryPeek(out string? oldestId) ||
            !_jobs.TryGetValue(oldestId, out Job? oldest) ||
            oldest.TerminalAt is null)
        {
            _retentionTimer?.Change(Timeout.InfiniteTimeSpan, Timeout.InfiniteTimeSpan);
            return;
        }

        TimeSpan due = oldest.TerminalAt.Value + _lifecycle.TerminalRetention - now;
        if (due < TimeSpan.Zero)
            due = TimeSpan.Zero;
        if (_retentionTimer is null)
        {
            _retentionTimer = _timeProvider.CreateTimer(
                static state => ((YoloVideoLiveCoordinator)state!).ExpireRetention(),
                this,
                due,
                Timeout.InfiniteTimeSpan);
        }
        else
        {
            _retentionTimer.Change(due, Timeout.InfiniteTimeSpan);
        }
    }

    private void ExpireRetention()
    {
        lock (_gate)
            PruneTerminalJobsCore(_timeProvider.GetUtcNow());
    }

    private static bool TryParseSseCursor(string value, out long cursor)
    {
        cursor = 0;
        if (value.Length == 0)
            return false;
        foreach (char character in value)
        {
            if (character is < '0' or > '9')
                return false;
            int digit = character - '0';
            if (cursor > (long.MaxValue - digit) / 10)
                return false;
            cursor = cursor * 10 + digit;
        }
        return true;
    }

    public void Dispose()
    {
        ITimer? timer;
        lock (_gate)
        {
            if (_disposed)
                return;
            _disposed = true;
            timer = _retentionTimer;
            _retentionTimer = null;
            foreach (Job job in _jobs.Values)
            {
                foreach (YoloVideoSseSubscription subscription in job.Subscribers.ToArray())
                    ReleaseSseSubscriptionCore(subscription);
            }
        }
        timer?.Dispose();
    }

    private static YoloVideoWebError ToWebError(Exception error) => error switch
    {
        YoloVideoSourceException source => new(source.Error.ToString(), source.IsRetryable),
        EngineException engine => new(engine.Code.ToString(), false),
        OperationCanceledException => new("Cancelled", false),
        _ => new("Failed", false),
    };

    private sealed class Job
    {
        private YoloModelLease? _lease;
        private CancellationTokenSource? _cancellation;
        private ITimer? _timer;

        internal Job(
            string id,
            YoloVideoSourceConfiguration source,
            YoloModelLease lease,
            DateTimeOffset queuedAt,
            TimeSpan maximumDuration,
            TimeProvider timeProvider)
        {
            Id = id;
            Source = source;
            _lease = lease;
            _cancellation = new CancellationTokenSource();
            QueuedAt = queuedAt;
            State = YoloVideoJobState.Queued;
            _timer = timeProvider.CreateTimer(
                static state => ((Job)state!).ExpireLimit(),
                this,
                maximumDuration,
                Timeout.InfiniteTimeSpan);
        }

        internal string Id { get; }
        internal YoloVideoSourceConfiguration Source { get; }
        internal YoloModelLease ModelLease => _lease ??
            throw new InvalidOperationException("The live model lease has been released.");
        internal CancellationTokenSource Cancellation => _cancellation ??
            throw new InvalidOperationException("The live cancellation source has been released.");
        internal DateTimeOffset QueuedAt { get; }
        internal DateTimeOffset? TerminalAt { get; set; }
        internal YoloVideoJobState State { get; set; }
        internal YoloVideoLiveTrigger Trigger { get; set; }
        internal long ConnectionEpoch { get; set; }
        internal int ReconnectAttempt { get; set; }
        internal YoloVideoReconnectReason? StateReason { get; set; }
        internal int? StateRetryDelayMilliseconds { get; set; }
        internal long FramesRead { get; set; }
        internal long FramesSelected { get; set; }
        internal long FramesProcessed { get; set; }
        internal long FramesDroppedByRate { get; set; }
        internal long FramesDroppedByQueue { get; set; }
        internal long FramesDroppedByAge { get; set; }
        internal long FramesDroppedByReconnect { get; set; }
        internal long DecodeFailures { get; set; }
        internal long ReconnectAttempts { get; set; }
        internal long Reconnects { get; set; }
        internal long ObservedDroppedFrames { get; set; }
        internal int PeakOwnedFrames { get; set; }
        internal long PeakOwnedBytes { get; set; }
        internal YoloVideoWebError? Error { get; set; }
        internal Task? Worker { get; set; }
        internal TaskCompletionSource Completion { get; } =
            new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal YoloVideoSseWriter Sse { get; } = new();
        internal HashSet<YoloVideoSseSubscription> Subscribers { get; } = [];
        internal List<YoloVideoLiveStateObservation> StateHistory { get; } = [];
        internal Action? LimitExpired { get; set; }

        internal YoloModelLease? ReleaseLease() => Interlocked.Exchange(ref _lease, null);
        internal CancellationTokenSource? ReleaseCancellation() => Interlocked.Exchange(ref _cancellation, null);
        internal ITimer? ReleaseTimer() => Interlocked.Exchange(ref _timer, null);

        private void ExpireLimit() => LimitExpired?.Invoke();
    }
}

internal interface IYoloVideoLiveRunner
{
    IAsyncEnumerable<YoloVideoEvent> RunAsync(
        YoloModel model,
        YoloVideoSourceConfiguration source,
        CancellationToken cancellationToken);
}

internal sealed class YoloVideoLiveRunner : IYoloVideoLiveRunner
{
    public IAsyncEnumerable<YoloVideoEvent> RunAsync(
        YoloModel model,
        YoloVideoSourceConfiguration source,
        CancellationToken cancellationToken)
    {
        var rtspOptions = new FfmpegRtspOptions
        {
            Decoder = new FfmpegVideoOptions
            {
                OpenTimeout = TimeSpan.FromMilliseconds(source.OpenTimeoutMilliseconds),
                ReadTimeout = TimeSpan.FromMilliseconds(source.ReadTimeoutMilliseconds),
            },
            InitialReconnectDelay = TimeSpan.FromMilliseconds(
                source.InitialReconnectDelayMilliseconds),
            MaximumReconnectDelay = TimeSpan.FromMilliseconds(
                source.MaximumReconnectDelayMilliseconds),
            MaximumReconnectAttempts = source.MaximumReconnectAttempts,
            ApplyJitter = source.ApplyJitter,
        };
        var videoOptions = new YoloVideoOptions
        {
            Mode = YoloVideoMode.Live,
            TargetFramesPerSecond = source.TargetFps,
            MaximumFrameAge = TimeSpan.FromMilliseconds(
                source.MaximumFrameAgeMilliseconds),
        };
        return model.DetectRtspAsync(
            new Uri(source.Uri, UriKind.Absolute),
            rtspOptions,
            videoOptions,
            cancellationToken);
    }
}
