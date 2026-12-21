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

internal readonly record struct YoloVideoLiveStateObservation(
    YoloVideoJobState State,
    long ConnectionEpoch,
    int ReconnectAttempt,
    DateTimeOffset ObservedAt);

internal sealed class YoloVideoLiveCoordinator : IHostedService
{
    private readonly YoloModelService _models;
    private readonly YoloVideoSourceConfigurationLoader _loader;
    private readonly IYoloVideoLiveRunner _runner;
    private readonly IHostApplicationLifetime _lifetime;
    private readonly TimeProvider _timeProvider;
    private readonly YoloVideoLiveLimits _limits;
    private readonly object _gate = new();
    private readonly Dictionary<string, YoloVideoSourceConfiguration> _sources =
        new(StringComparer.Ordinal);
    private readonly Dictionary<string, Job> _jobs = new(StringComparer.Ordinal);
    private readonly List<string> _jobOrder = [];
    private bool _accepting;
    private int _activeJobs;
    private int _pendingAdmissions;

    public YoloVideoLiveCoordinator(
        YoloModelService models,
        YoloVideoSourceConfigurationLoader loader,
        IYoloVideoLiveRunner runner,
        IHostApplicationLifetime lifetime)
        : this(models, loader, runner, lifetime, TimeProvider.System, YoloVideoLiveLimits.Production)
    {
    }

    internal YoloVideoLiveCoordinator(
        YoloModelService models,
        YoloVideoSourceConfigurationLoader loader,
        IYoloVideoLiveRunner runner,
        IHostApplicationLifetime lifetime,
        TimeProvider timeProvider,
        YoloVideoLiveLimits limits)
    {
        ArgumentNullException.ThrowIfNull(models);
        ArgumentNullException.ThrowIfNull(loader);
        ArgumentNullException.ThrowIfNull(runner);
        ArgumentNullException.ThrowIfNull(lifetime);
        ArgumentNullException.ThrowIfNull(timeProvider);
        if (limits.MaximumActiveJobs <= 0 || limits.MaximumProcessedFrames <= 0 ||
            limits.MaximumDuration <= TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(limits));

        _models = models;
        _loader = loader;
        _runner = runner;
        _lifetime = lifetime;
        _timeProvider = timeProvider;
        _limits = limits;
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
            cancellation.Cancel();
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
                var job = new Job(jobId, source, lease, queuedAt, _limits.MaximumDuration);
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
            RecordStateCore(job);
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
        YoloModelLease? lease;
        CancellationTokenSource? cancellation;
        Timer? timer;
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
            RecordStateCore(job);
            _activeJobs--;
            lease = job.ReleaseLease();
            cancellation = job.ReleaseCancellation();
            timer = job.ReleaseTimer();
            job.Worker = null;
        }

        timer?.Dispose();
        cancellation?.Dispose();
        lease?.Dispose();
        return Task.CompletedTask;
    }

    private bool TrySetTriggerCore(Job job, YoloVideoLiveTrigger trigger)
    {
        if (job.Trigger != YoloVideoLiveTrigger.None || job.TerminalAt is not null)
            return false;
        job.Trigger = trigger;
        if (trigger == YoloVideoLiveTrigger.Stop)
            job.State = YoloVideoJobState.Stopping;
        RecordStateCore(job);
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

    private void RecordStateCore(Job job) => job.StateHistory.Add(new(
        job.State,
        job.ConnectionEpoch,
        job.ReconnectAttempt,
        _timeProvider.GetUtcNow()));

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
        private Timer? _timer;

        internal Job(
            string id,
            YoloVideoSourceConfiguration source,
            YoloModelLease lease,
            DateTimeOffset queuedAt,
            TimeSpan maximumDuration)
        {
            Id = id;
            Source = source;
            _lease = lease;
            _cancellation = new CancellationTokenSource();
            QueuedAt = queuedAt;
            State = YoloVideoJobState.Queued;
            _timer = new Timer(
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
        internal List<YoloVideoLiveStateObservation> StateHistory { get; } = [];
        internal Action? LimitExpired { get; set; }

        internal YoloModelLease? ReleaseLease() => Interlocked.Exchange(ref _lease, null);
        internal CancellationTokenSource? ReleaseCancellation() => Interlocked.Exchange(ref _cancellation, null);
        internal Timer? ReleaseTimer() => Interlocked.Exchange(ref _timer, null);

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
