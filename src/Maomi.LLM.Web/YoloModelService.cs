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

    internal YoloModelLease(YoloModel model, SemaphoreSlim gate)
    {
        Model = model;
        _gate = gate;
    }

    internal YoloModel Model { get; }

    public void Dispose() => Interlocked.Exchange(ref _gate, null)?.Release();
}

internal sealed class YoloModelService : IHostedService, IDisposable
{
    private const long MaximumEncodedImageBytes = 4 * 1024 * 1024;
    private const int MaximumBase64Characters = (int)((MaximumEncodedImageBytes + 2) / 3 * 4);
    private const long MaximumControlledBytes = 512L << 20;
    private const int MaximumSessions = 4;

    private sealed class Slot(string id)
    {
        public readonly string Id = id;
        public readonly SemaphoreSlim Gate = new(1, 1);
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
        YoloModelLeaseResult leaseResult = await TryAcquireAsync(request.Model, cancellationToken);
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
            if (string.IsNullOrWhiteSpace(request.Image) || request.Image.Length > MaximumBase64Characters)
                return Results.BadRequest(new ApiError("image 必须是不超过 4 MiB 的有效 PNG/JPEG Base64。"));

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
            using YoloSession session = model.CreateSession();
            YoloBox[] boxes = session.Detect(encoded, options, cancellationToken).ToArray();
            return Results.Ok(new YoloDetectionResponse(boxes));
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

    internal async ValueTask<YoloModelLeaseResult> TryAcquireAsync(
        string id,
        CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(id) || !_slots.TryGetValue(id, out Slot? slot))
            return new(YoloModelLeaseStatus.NotFound, null);
        if (_stopping || slot.Model is null)
            return new(YoloModelLeaseStatus.Unavailable, null);
        if (!await slot.Gate.WaitAsync(0, cancellationToken).ConfigureAwait(false))
            return new(YoloModelLeaseStatus.Busy, null);

        YoloModel? model = slot.Model;
        if (_stopping || model is null)
        {
            slot.Gate.Release();
            return new(YoloModelLeaseStatus.Unavailable, null);
        }
        return new(YoloModelLeaseStatus.Acquired, new YoloModelLease(model, slot.Gate));
    }

    public async Task StopAsync(CancellationToken cancellationToken)
    {
        _stopping = true;
        foreach (Slot slot in _slots.Values)
        {
            await slot.Gate.WaitAsync(cancellationToken);
            try
            {
                YoloModel? model = slot.Model;
                slot.Model = null;
                model?.Dispose();
            }
            finally
            {
                slot.Gate.Release();
            }
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _stopping = true;
        DisposeModels();
        foreach (Slot slot in _slots.Values)
            slot.Gate.Dispose();
    }

    private void Register(string directory, string id, CancellationToken cancellationToken)
    {
        if (!_slots.TryAdd(id, new Slot(id)))
        {
            _log.LogWarning("Duplicate local YOLO model ID {Id} was ignored", id);
            return;
        }

        Slot slot = _slots[id];
        try
        {
            slot.Model = YoloRuntime.LoadShared(directory, _budget, cancellationToken);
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
