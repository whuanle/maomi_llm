using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization.Metadata;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Vision.Video;
using Maomi.LLM.Runtime.Models.Vision.Yolo;
using Microsoft.AspNetCore.Http.Features;

namespace Maomi.LLM.Web;

internal sealed class YoloVideoUploadService : IDisposable
{
    internal const long MaximumBodyBytes = 512L << 20;
    private const int CopyBufferBytes = 64 * 1024;
    private const int MaximumConcurrentUploads = 2;
    private const long MaximumGlobalUploadBytes = 1L << 30;
    private static readonly TimeSpan NoProgressTimeout = TimeSpan.FromSeconds(15);
    private static readonly TimeSpan FullCopyTimeout = TimeSpan.FromMinutes(10);

    private readonly YoloModelService _models;
    private readonly IHostApplicationLifetime _lifetime;
    private readonly SemaphoreSlim _uploadGate;
    private readonly object _reservationGate = new();
    private readonly string _tempRoot;
    private readonly long _maximumGlobalUploadBytes;
    private readonly long _maximumDiskReservationBytes;
    private readonly TimeSpan _noProgressTimeout;
    private readonly TimeSpan _fullCopyTimeout;
    private long _globalUploadBytes;
    private long _diskReservationBytes;

    public YoloVideoUploadService(
        YoloModelService models,
        IHostApplicationLifetime lifetime,
        IConfiguration configuration)
    {
        _models = models;
        _lifetime = lifetime;
        int maximumConcurrentUploads = GetPositiveInt(
            configuration["MAOMI_YOLO_VIDEO_MAX_CONCURRENT_UPLOADS"],
            MaximumConcurrentUploads);
        _uploadGate = new SemaphoreSlim(maximumConcurrentUploads, maximumConcurrentUploads);
        _maximumGlobalUploadBytes = GetPositiveLong(
            configuration["MAOMI_YOLO_VIDEO_MAX_GLOBAL_UPLOAD_BYTES"],
            MaximumGlobalUploadBytes);
        _maximumDiskReservationBytes = GetPositiveLong(
            configuration["MAOMI_YOLO_VIDEO_DISK_CAPACITY_BYTES"],
            MaximumGlobalUploadBytes);
        _noProgressTimeout = GetPositiveTimeSpanSeconds(
            configuration["MAOMI_YOLO_VIDEO_NO_PROGRESS_TIMEOUT_SECONDS"],
            NoProgressTimeout);
        _fullCopyTimeout = GetPositiveTimeSpanSeconds(
            configuration["MAOMI_YOLO_VIDEO_COPY_TIMEOUT_SECONDS"],
            FullCopyTimeout);

        string configuredRoot = configuration["MAOMI_YOLO_VIDEO_TEMP_DIR"] ??
            Path.Combine(
                configuration["MAOMI_DATA"] ?? Path.Combine(AppContext.BaseDirectory, "data"),
                "yolo-video-uploads");
        _tempRoot = Path.GetFullPath(configuredRoot);
        Directory.CreateDirectory(_tempRoot);
        DirectoryInfo root = new(_tempRoot);
        if ((root.Attributes & FileAttributes.ReparsePoint) != 0)
            throw new InvalidOperationException("YOLO video upload storage must be a regular server-owned directory.");
    }

    public async Task ExecuteAsync(HttpContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        CancellationToken requestToken = context.RequestAborted;

        if (!TryReadOptions(context.Request.Query, out UploadQuery? query))
        {
            await WritePreHeaderStatusAsync(context, StatusCodes.Status400BadRequest, requestToken);
            return;
        }

        if (!TryValidateContentType(context.Request.ContentType))
        {
            await WritePreHeaderStatusAsync(context, StatusCodes.Status415UnsupportedMediaType, requestToken);
            return;
        }

        if (context.Request.ContentLength is > MaximumBodyBytes)
        {
            await WritePreHeaderStatusAsync(context, StatusCodes.Status413PayloadTooLarge, requestToken);
            return;
        }

        YoloModelAvailability availability = _models.GetAvailability(query!.Model);
        if (availability != YoloModelAvailability.Available)
        {
            await WritePreHeaderStatusAsync(
                context,
                availability == YoloModelAvailability.NotFound
                    ? StatusCodes.Status404NotFound
                    : StatusCodes.Status409Conflict,
                requestToken);
            return;
        }

        if (!await _uploadGate.WaitAsync(0, requestToken).ConfigureAwait(false))
        {
            await WritePreHeaderStatusAsync(context, StatusCodes.Status429TooManyRequests, requestToken);
            return;
        }

        long reservationBytes = context.Request.ContentLength ?? MaximumBodyBytes;
        bool globalReserved = false;
        bool diskReserved = false;
        YoloModelLease? modelLease = null;
        string? uploadPath = null;
        try
        {
            if (!TryReserve(ref _globalUploadBytes, reservationBytes, _maximumGlobalUploadBytes))
            {
                await WritePreHeaderStatusAsync(context, StatusCodes.Status429TooManyRequests, requestToken);
                return;
            }
            globalReserved = true;

            YoloModelLeaseResult leaseResult = await _models.TryAcquireAsync(query.Model, requestToken)
                .ConfigureAwait(false);
            if (leaseResult.Lease is null)
            {
                await WritePreHeaderStatusAsync(
                    context,
                    leaseResult.Status switch
                    {
                        YoloModelLeaseStatus.NotFound => StatusCodes.Status404NotFound,
                        YoloModelLeaseStatus.Busy => StatusCodes.Status429TooManyRequests,
                        _ => StatusCodes.Status409Conflict,
                    },
                    requestToken);
                return;
            }
            modelLease = leaseResult.Lease;

            if (!TryReserve(ref _diskReservationBytes, reservationBytes, _maximumDiskReservationBytes))
            {
                await WritePreHeaderStatusAsync(context, StatusCodes.Status507InsufficientStorage, requestToken);
                return;
            }
            diskReserved = true;

            if (!TryCreateUploadFile(out uploadPath, reservationBytes))
            {
                await WritePreHeaderStatusAsync(context, StatusCodes.Status507InsufficientStorage, requestToken);
                return;
            }

            SetRequestBodyLimit(context);
            bool copied;
            try
            {
                copied = await CopyRequestAsync(context, uploadPath!, requestToken).ConfigureAwait(false);
            }
            catch (PayloadTooLargeUploadException)
            {
                await WritePreHeaderStatusAsync(context, StatusCodes.Status413PayloadTooLarge, requestToken);
                return;
            }
            catch (UploadTimeoutException)
            {
                await WritePreHeaderStatusAsync(context, StatusCodes.Status408RequestTimeout, requestToken);
                return;
            }
            catch (OperationCanceledException) when (
                requestToken.IsCancellationRequested || _lifetime.ApplicationStopping.IsCancellationRequested)
            {
                return;
            }
            catch (IOException)
            {
                await WritePreHeaderStatusAsync(context, StatusCodes.Status400BadRequest, requestToken);
                return;
            }

            if (!copied)
            {
                await WritePreHeaderStatusAsync(context, StatusCodes.Status400BadRequest, requestToken);
                return;
            }

            await StreamResultsAsync(
                context,
                uploadPath!,
                modelLease.Model,
                query,
                requestToken,
                _lifetime.ApplicationStopping).ConfigureAwait(false);
        }
        finally
        {
            if (uploadPath is not null)
                DeleteContainedFile(uploadPath);
            if (diskReserved)
                Release(ref _diskReservationBytes, reservationBytes);
            modelLease?.Dispose();
            if (globalReserved)
                Release(ref _globalUploadBytes, reservationBytes);
            _uploadGate.Release();
        }
    }

    public void Dispose() => _uploadGate.Dispose();

    private async Task<bool> CopyRequestAsync(
        HttpContext context,
        string uploadPath,
        CancellationToken requestToken)
    {
        using CancellationTokenSource copy = CancellationTokenSource.CreateLinkedTokenSource(
            requestToken,
            _lifetime.ApplicationStopping);
        copy.CancelAfter(_fullCopyTimeout);

        byte[] buffer = GC.AllocateUninitializedArray<byte>(CopyBufferBytes);
        long total = 0;
        try
        {
            await using FileStream file = new(
                uploadPath,
                FileMode.Open,
                FileAccess.Write,
                FileShare.None,
                CopyBufferBytes,
                FileOptions.Asynchronous | FileOptions.SequentialScan);
            while (true)
            {
                int read = await ReadWithProgressDeadlineAsync(
                    context.Request.Body,
                    buffer,
                    copy.Token,
                    requestToken).ConfigureAwait(false);
                if (read == 0)
                    break;
                total = checked(total + read);
                if (total > MaximumBodyBytes)
                    throw new PayloadTooLargeUploadException();
                await file.WriteAsync(buffer.AsMemory(0, read), copy.Token).ConfigureAwait(false);
            }
            await file.FlushAsync(copy.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (
            copy.IsCancellationRequested &&
            !requestToken.IsCancellationRequested &&
            !_lifetime.ApplicationStopping.IsCancellationRequested)
        {
            throw new UploadTimeoutException();
        }
        return total > 0;
    }

    private async ValueTask<int> ReadWithProgressDeadlineAsync(
        Stream stream,
        Memory<byte> buffer,
        CancellationToken copyToken,
        CancellationToken requestToken)
    {
        using CancellationTokenSource progress = CancellationTokenSource.CreateLinkedTokenSource(copyToken);
        progress.CancelAfter(_noProgressTimeout);
        try
        {
            return await stream.ReadAsync(buffer, progress.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (
            progress.IsCancellationRequested &&
            !requestToken.IsCancellationRequested &&
            !_lifetime.ApplicationStopping.IsCancellationRequested &&
            !copyToken.IsCancellationRequested)
        {
            throw new UploadTimeoutException();
        }
    }

    private static async Task StreamResultsAsync(
        HttpContext context,
        string uploadPath,
        YoloModel model,
        UploadQuery query,
        CancellationToken requestToken,
        CancellationToken applicationStopping)
    {
        HttpResponse response = context.Response;
        using CancellationTokenSource processing = CancellationTokenSource.CreateLinkedTokenSource(
            requestToken,
            applicationStopping);
        response.StatusCode = StatusCodes.Status200OK;
        response.ContentType = "application/x-ndjson";
        response.Headers.CacheControl = "no-store";
        await response.StartAsync(processing.Token).ConfigureAwait(false);

        long framesRead = 0;
        long framesSelected = 0;
        long framesProcessed = 0;
        int peakOwnedFrames = 0;
        long peakOwnedBytes = 0;
        try
        {
            var options = new YoloVideoOptions
            {
                Mode = YoloVideoMode.Offline,
                Detection = new YoloOptions
                {
                    ConfidenceThreshold = query.Confidence ?? 0.25f,
                    IouThreshold = query.Iou ?? 0.45f,
                },
            };
            await using IAsyncEnumerator<YoloVideoEvent> events = model
                .DetectVideoFileAsync(uploadPath, videoOptions: options, cancellationToken: processing.Token)
                .GetAsyncEnumerator(processing.Token);
            while (await events.MoveNextAsync().ConfigureAwait(false))
            {
                YoloVideoEvent @event = events.Current;
                if (@event.Frame is not { } frame)
                    continue;
                framesRead++;
                framesSelected++;
                framesProcessed++;
                peakOwnedFrames = Math.Max(peakOwnedFrames, 1);
                peakOwnedBytes = Math.Max(peakOwnedBytes, frame.Frame.Geometry.PixelExtentBytes);
                var data = new YoloVideoNdjsonFrame(
                    "frame",
                    frame.Frame.SequenceNumber,
                    frame.Frame.ConnectionEpoch,
                    frame.Frame.PresentationTimestamp?.SecondsFromEpoch,
                    frame.Boxes);
                await WriteLineAsync(
                    response,
                    data,
                    WebJson.Default.YoloVideoNdjsonFrame,
                    processing.Token).ConfigureAwait(false);
            }

            var statistics = new YoloVideoWebStatistics(
                framesRead,
                framesSelected,
                framesProcessed,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                peakOwnedFrames,
                peakOwnedBytes);
            await WriteLineAsync(
                response,
                new YoloVideoNdjsonComplete("complete", statistics),
                WebJson.Default.YoloVideoNdjsonComplete,
                processing.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (
            requestToken.IsCancellationRequested || applicationStopping.IsCancellationRequested)
        {
            return;
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            try
            {
                await WriteLineAsync(
                    response,
                    new YoloVideoNdjsonError("error", ToWebError(error)),
                    WebJson.Default.YoloVideoNdjsonError,
                    processing.Token).ConfigureAwait(false);
            }
            catch (Exception writeError) when (
                writeError is IOException or OperationCanceledException)
            {
                return;
            }
        }
    }

    private static async Task WriteLineAsync<T>(
        HttpResponse response,
        T value,
        JsonTypeInfo<T> typeInfo,
        CancellationToken cancellationToken)
    {
        await JsonSerializer.SerializeAsync(response.Body, value, typeInfo, cancellationToken)
            .ConfigureAwait(false);
        await response.Body.WriteAsync("\n"u8.ToArray(), cancellationToken).ConfigureAwait(false);
        await response.Body.FlushAsync(cancellationToken).ConfigureAwait(false);
    }

    private bool TryCreateUploadFile(out string? path, long reservationBytes)
    {
        path = null;
        try
        {
            DirectoryInfo root = new(_tempRoot);
            if ((root.Attributes & FileAttributes.ReparsePoint) != 0)
                return false;
            DriveInfo drive = new(Path.GetPathRoot(root.FullName) ?? root.FullName);
            if (drive.AvailableFreeSpace < reservationBytes)
                return false;

            for (int attempt = 0; attempt < 8; attempt++)
            {
                string candidate = Path.GetFullPath(Path.Combine(
                    _tempRoot,
                    $"{Guid.NewGuid():N}.upload"));
                if (!IsContained(candidate))
                    return false;
                try
                {
                    using FileStream file = new(
                        candidate,
                        FileMode.CreateNew,
                        FileAccess.Write,
                        FileShare.None,
                        4096,
                        FileOptions.Asynchronous);
                    path = candidate;
                    return true;
                }
                catch (IOException)
                {
                }
            }
            return false;
        }
        catch (Exception error) when (
            error is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
            return false;
        }
    }

    private void DeleteContainedFile(string path)
    {
        if (!IsContained(path))
            throw new InvalidOperationException("YOLO video upload path escaped server storage.");
        try
        {
            File.Delete(path);
        }
        catch (Exception error) when (
            error is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
        {
        }
    }

    private bool IsContained(string path)
    {
        string fullPath = Path.GetFullPath(path);
        string prefix = Path.TrimEndingDirectorySeparator(_tempRoot) + Path.DirectorySeparatorChar;
        return fullPath.StartsWith(prefix, StringComparison.OrdinalIgnoreCase);
    }

    private bool TryReserve(ref long total, long bytes, long maximum)
    {
        lock (_reservationGate)
        {
            if (bytes > maximum - total)
                return false;
            total += bytes;
            return true;
        }
    }

    private void Release(ref long total, long bytes)
    {
        lock (_reservationGate)
            total -= bytes;
    }

    private static bool TryReadOptions(IQueryCollection values, out UploadQuery? query)
    {
        query = null;
        if (values.Count is < 1 or > 3)
            return false;
        foreach (string key in values.Keys)
        {
            if (!key.Equals("model", StringComparison.Ordinal) &&
                !key.Equals("confidence", StringComparison.Ordinal) &&
                !key.Equals("iou", StringComparison.Ordinal))
                return false;
            if (values[key].Count != 1)
                return false;
        }

        string? model = values["model"].ToString();
        if (string.IsNullOrWhiteSpace(model) || model.Length > 255 ||
            !TryReadFloat(values, "confidence", out float? confidence) ||
            !TryReadFloat(values, "iou", out float? iou) ||
            confidence is < 0 or > 1 || iou is < 0 or > 1 ||
            confidence is float confidenceValue && !float.IsFinite(confidenceValue) ||
            iou is float iouValue && !float.IsFinite(iouValue))
            return false;
        query = new UploadQuery(model, confidence, iou);
        return true;
    }

    private static bool TryReadFloat(IQueryCollection values, string key, out float? value)
    {
        value = null;
        if (!values.TryGetValue(key, out Microsoft.Extensions.Primitives.StringValues raw))
            return true;
        if (raw.Count != 1 ||
            !float.TryParse(raw[0], NumberStyles.Float, CultureInfo.InvariantCulture, out float parsed))
            return false;
        value = parsed;
        return true;
    }

    private static bool TryValidateContentType(string? contentType)
    {
        if (string.IsNullOrWhiteSpace(contentType))
            return false;
        int parameter = contentType.IndexOf(';');
        string mediaType = parameter >= 0 ? contentType[..parameter].Trim() : contentType.Trim();
        return mediaType.Equals("video/mp4", StringComparison.OrdinalIgnoreCase) ||
            mediaType.Equals("video/x-matroska", StringComparison.OrdinalIgnoreCase) ||
            mediaType.Equals("video/matroska", StringComparison.OrdinalIgnoreCase);
    }

    private static void SetRequestBodyLimit(HttpContext context)
    {
        IHttpMaxRequestBodySizeFeature? feature = context.Features.Get<IHttpMaxRequestBodySizeFeature>();
        if (feature is not null && !feature.IsReadOnly)
            feature.MaxRequestBodySize = MaximumBodyBytes;
    }

    private static YoloVideoWebError ToWebError(Exception error) => error switch
    {
        YoloVideoSourceException source => new(source.Error.ToString(), source.IsRetryable),
        EngineException engine => new(engine.Code.ToString(), false),
        ArgumentException or FormatException or InvalidDataException => new("InvalidVideo", false),
        _ => new("Failed", false),
    };

    private static async Task WritePreHeaderStatusAsync(
        HttpContext context,
        int status,
        CancellationToken cancellationToken)
    {
        if (context.Response.HasStarted)
            return;
        context.Response.StatusCode = status;
        try
        {
            await context.Response.StartAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
        }
    }

    private static int GetPositiveInt(string? value, int fallback) =>
        int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out int parsed) && parsed > 0
            ? parsed
            : fallback;

    private static long GetPositiveLong(string? value, long fallback) =>
        long.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out long parsed) && parsed > 0
            ? parsed
            : fallback;

    private static TimeSpan GetPositiveTimeSpanSeconds(string? value, TimeSpan fallback) =>
        double.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out double seconds) &&
        double.IsFinite(seconds) && seconds > 0
            ? TimeSpan.FromSeconds(seconds)
            : fallback;

    private sealed record UploadQuery(string Model, float? Confidence, float? Iou);
    private sealed class UploadTimeoutException : Exception;
    private sealed class PayloadTooLargeUploadException : Exception;
}
