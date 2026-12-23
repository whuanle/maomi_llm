using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Memory;
using Maomi.LLM.Runtime.Models.Vision.Yolo;

namespace Maomi.LLM.Web;

internal enum YoloModelAvailability
{
    Available,
    NotFound,
    Unavailable,
}

internal enum YoloModelLeaseStatus
{
    Acquired,
    NotFound,
    Unavailable,
    Busy,
}

internal readonly record struct YoloModelLeaseResult(
    YoloModelLeaseStatus Status,
    YoloModelLease? Lease);

internal sealed class YoloModelLease : IDisposable
{
    private SemaphoreSlim? _gate;

    private readonly SemaphoreSlim _global;

    internal YoloModelLease(YoloModel model, SemaphoreSlim gate, SemaphoreSlim global)
    {
        Model = model;
        _gate = gate;
        _global = global;
    }

    internal YoloModel Model { get; }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _gate, null) is not { } gate) return;
        _global.Release();
        gate.Release();
    }
}

internal sealed class YoloModelService : IHostedService, IDisposable
{
    private const long MaximumEncodedImageBytes = 4 * 1024 * 1024;
    private const int MaximumBase64Characters = (int)((MaximumEncodedImageBytes + 2) / 3 * 4);
    private const long MaximumControlledBytes = 512L << 20;
    private const int MaximumSessions = 4;

    private readonly SemaphoreSlim _global = new(MaximumSessions, MaximumSessions);
    private readonly YoloSessionPool _sessions = new();
    private readonly int _parallelism;
    private readonly object _queueLock = new();
    private const long QueueByteLimit = 64L << 20;
    private const int QueueLimit = 32;
    private static readonly TimeSpan QueueTimeout = TimeSpan.FromSeconds(3);
    private long _largestWorkspace;
    private int _queued;
    private long _queuedBytes;

    private sealed class Slot(string id, int parallelism)
    {
        public readonly string Id = id;
        public readonly SemaphoreSlim Gate = new(parallelism, parallelism);
        public YoloModel? Model;
        public string? Error;
    }

    private readonly Dictionary<string, Slot> _slots = new(StringComparer.Ordinal);
    private readonly MemoryBudget _budget = new(MaximumControlledBytes, MaximumSessions,
        Math.Min(4, Environment.ProcessorCount));
    private readonly string? _configuredDirectory;
    private readonly ILogger<YoloModelService> _log;
    private volatile bool _stopping;
    private bool _disposed;

    public YoloModelService(IConfiguration configuration, ILogger<YoloModelService> log)
    {
        _configuredDirectory = configuration["MAOMI_YOLO_MODEL_DIR"];
        _log = log;
        string? configured = configuration["MAOMI_YOLO_MODEL_CONCURRENCY"];
        if (!int.TryParse(configured ?? "1", out _parallelism) || _parallelism is < 1 or > MaximumSessions)
            throw new ArgumentOutOfRangeException("MAOMI_YOLO_MODEL_CONCURRENCY",
                $"Choose between 1 and {MaximumSessions} sessions per model.");
    }

    public Task StartAsync(CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(_configuredDirectory))
            return Task.CompletedTask;

        string root;
        try
        {
            root = Path.GetFullPath(_configuredDirectory);
            DirectoryInfo rootInfo = new(root);
            if (!rootInfo.Exists || (rootInfo.Attributes & FileAttributes.ReparsePoint) != 0)
            {
                _log.LogWarning("Configured local YOLO model directory is missing or is not a local directory: {Path}", root);
                return Task.CompletedTask;
            }

            if (File.Exists(Path.Combine(root, "meta.json")))
                Register(root, rootInfo.Name, cancellationToken);

            foreach (string directory in Directory.EnumerateDirectories(root).Order(StringComparer.Ordinal))
            {
                cancellationToken.ThrowIfCancellationRequested();
                DirectoryInfo info = new(directory);
                if ((info.Attributes & FileAttributes.ReparsePoint) != 0 ||
                    !File.Exists(Path.Combine(info.FullName, "meta.json")))
                    continue;
                Register(info.FullName, info.Name, cancellationToken);
            }
        }
        catch (OperationCanceledException)
        {
            DisposeModels();
            throw;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            _log.LogWarning(error, "Unable to enumerate configured local YOLO model directory {Path}", _configuredDirectory);
        }
        return Task.CompletedTask;
    }

    public async Task<IResult> Detect(YoloDetectRequest request, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (string.IsNullOrWhiteSpace(request.Model))
            return Results.BadRequest(new ApiError("模型 ID 不能为空。"));
        YoloModelAvailability availability = GetAvailability(request.Model);
        if (availability != YoloModelAvailability.Available)
            return availability == YoloModelAvailability.NotFound
                ? Results.NotFound()
                : Results.Conflict(new ApiError("本地 YOLO 模型尚未可用。"));
        if (string.IsNullOrWhiteSpace(request.Image) || request.Image.Length > MaximumBase64Characters)
            return Results.BadRequest(new ApiError("image 必须是不超过 4 MiB 的有效 PNG/JPEG Base64。"));
        YoloModelLeaseResult leaseResult = await AcquireImageAsync(
            request.Model, request.Image.Length * sizeof(char), cancellationToken);
        if (leaseResult.Lease is null)
        {
            if (leaseResult.Status == YoloModelLeaseStatus.NotFound)
                return Results.NotFound();
            if (leaseResult.Status == YoloModelLeaseStatus.Busy)
                return Results.StatusCode(StatusCodes.Status429TooManyRequests);
            return Results.Conflict(new ApiError("本地 YOLO 模型尚未可用。"));
        }
        using YoloModelLease lease = leaseResult.Lease;

        try
        {
            YoloModel model = lease.Model;
            if (_stopping)
                return Results.Conflict(new ApiError("本地 YOLO 模型尚未可用。"));

            float confidence = request.Confidence ?? 0.25f;
            float iou = request.Iou ?? 0.45f;
            if (!float.IsFinite(confidence) || confidence is < 0 or > 1 ||
                !float.IsFinite(iou) || iou is < 0 or > 1)
                return Results.BadRequest(new ApiError("confidence 和 iou 必须是 [0,1] 内的有限数值。"));

            byte[] encoded;
            try
            {
                encoded = Convert.FromBase64String(request.Image);
            }
            catch (FormatException)
            {
                return Results.BadRequest(new ApiError("image 不是有效的 Base64。"));
            }
            if (encoded.LongLength == 0 || encoded.LongLength > MaximumEncodedImageBytes)
                return Results.BadRequest(new ApiError("image 必须是 1 字节至 4 MiB 的有效 PNG/JPEG。"));

            var options = new YoloOptions { ConfidenceThreshold = confidence, IouThreshold = iou };
            YoloSession session = _sessions.Rent(model);
            try
            {
                // Hold one shared CPU permit through decode, resize and NMS. The
                // inference owner reuses it and may borrow idle workers for convolution.
                IReadOnlyList<YoloBox> boxes = [];
                _budget.CpuScheduler.Execute(token =>
                    boxes = session.Detect(encoded, options, token), cancellationToken);
                return Results.Ok(new YoloDetectionResponse(boxes as YoloBox[] ?? boxes.ToArray()));
            }
            finally
            {
                _sessions.Return(model, session);
            }
        }
        catch (EngineException error) when (error.Code == EngineError.BudgetExceeded)
        {
            return Results.StatusCode(StatusCodes.Status429TooManyRequests);
        }
        catch (Exception error) when (error is ArgumentException or InvalidDataException or
            EngineException { Code: EngineError.InputLimitExceeded or EngineError.LimitExceeded })
        {
            return Results.BadRequest(new ApiError("请检查图片格式、尺寸和推理参数。"));
        }
    }

    internal YoloModelAvailability GetAvailability(string id)
    {
        if (string.IsNullOrWhiteSpace(id))
            return YoloModelAvailability.NotFound;
        if (!_slots.TryGetValue(id, out Slot? slot))
            return YoloModelAvailability.NotFound;
        return !_stopping && slot.Model is not null
            ? YoloModelAvailability.Available
            : YoloModelAvailability.Unavailable;
    }

    private async ValueTask<YoloModelLeaseResult> AcquireImageAsync(
        string id, int bytes, CancellationToken cancellationToken)
    {
        lock (_queueLock)
        {
            if (_queued >= QueueLimit || _queuedBytes + bytes > QueueByteLimit)
                return new(YoloModelLeaseStatus.Busy, null);
            _queued++;
            _queuedBytes += bytes;
        }
        try
        {
            using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
            deadline.CancelAfter(QueueTimeout);
            return await AcquireAsync(id, image: true, deadline.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            return new(YoloModelLeaseStatus.Busy, null);
        }
        finally
        {
            lock (_queueLock)
            {
                _queued--;
                _queuedBytes -= bytes;
            }
        }
    }

    internal ValueTask<YoloModelLeaseResult> TryAcquireAsync(string id, CancellationToken cancellationToken)
        => AcquireAsync(id, image: false, cancellationToken);

    private async ValueTask<YoloModelLeaseResult> AcquireAsync(
        string id, bool image, CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(id) || !_slots.TryGetValue(id, out Slot? slot))
            return new(YoloModelLeaseStatus.NotFound, null);
        if (_stopping || slot.Model is null)
            return new(YoloModelLeaseStatus.Unavailable, null);
        int wait = image ? Timeout.Infinite : 0;
        if (!await slot.Gate.WaitAsync(wait, cancellationToken).ConfigureAwait(false))
            return new(YoloModelLeaseStatus.Busy, null);

        bool acquired = false;
        bool transferred = false;
        try
        {
            acquired = await _global.WaitAsync(wait, cancellationToken).ConfigureAwait(false);
            if (!acquired)
                return new(YoloModelLeaseStatus.Busy, null);
            if (_stopping || slot.Model is not { } model)
                return new(YoloModelLeaseStatus.Unavailable, null);
            if (!image)
                _sessions.PrepareVideo();
            var lease = new YoloModelLease(model, slot.Gate, _global);
            transferred = true;
            return new(YoloModelLeaseStatus.Acquired, lease);
        }
        finally
        {
            if (!transferred)
            {
                if (acquired) _global.Release();
                slot.Gate.Release();
            }
        }
    }

    public async Task StopAsync(CancellationToken cancellationToken)
    {
        _stopping = true;
        foreach (Slot slot in _slots.Values)
        {
            int held = 0;
            try
            {
                for (; held < _parallelism; held++)
                    await slot.Gate.WaitAsync(cancellationToken);
                YoloModel? model = slot.Model;
                slot.Model = null;
                model?.Dispose();
            }
            finally
            {
                if (held > 0) slot.Gate.Release(held);
            }
        }
        _sessions.Dispose();
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _stopping = true;
        _sessions.Dispose();
        DisposeModels();
        _budget.CpuScheduler.Dispose();
        _global.Dispose();
        foreach (Slot slot in _slots.Values)
            slot.Gate.Dispose();
    }

    private void Register(string directory, string id, CancellationToken cancellationToken)
    {
        if (!_slots.TryAdd(id, new Slot(id, _parallelism)))
        {
            _log.LogWarning("Duplicate local YOLO model ID {Id} was ignored", id);
            return;
        }

        Slot slot = _slots[id];
        try
        {
            var model = YoloRuntime.LoadShared(directory, _budget, cancellationToken);
            try
            {
                // Registration runs serially before serving requests. Each newly
                // loaded model must leave room for any one registered workspace.
                long resident = _budget.ReservedBytes;
                using var probe = model.CreateSession();
                long workspace = _budget.ReservedBytes - resident;
                if (_largestWorkspace > _budget.CapacityBytes - resident)
                    throw new InvalidOperationException("Insufficient capacity for an existing YOLO session.");
                _largestWorkspace = Math.Max(_largestWorkspace, workspace);
                slot.Model = model;
            }
            catch
            {
                model.Dispose();
                throw;
            }
            _log.LogInformation("Loaded local YOLO model {Id}", id);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception error) when (error is not OutOfMemoryException and not StackOverflowException and not AccessViolationException)
        {
            slot.Error = error.Message;
            _log.LogWarning(error, "Local YOLO model {Id} is configured but inactive", id);
        }
    }

    private void DisposeModels()
    {
        foreach (Slot slot in _slots.Values)
        {
            YoloModel? model = slot.Model;
            slot.Model = null;
            model?.Dispose();
        }
    }
}
