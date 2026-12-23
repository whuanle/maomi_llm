using System.Collections.Concurrent;
using System.Diagnostics;
using System.Net;
using System.Threading.Channels;
using System.Threading.RateLimiting;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV6;

#if OCR_V4_FP32
using V4Fp32 = Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.Fp32.PpOcrV4Fp32Runtime;
#else
using V4Fp32 = Maomi.LLM.Runtime.Models.Ocr.PpOcrV4.PpOcrV4Runtime;
#endif

// Loopback-only benchmark. POST and response timings include the complete JSON body.
var builder = WebApplication.CreateSlimBuilder(args);
var config = builder.Configuration;
int Get(string key, int fallback, int min, int max)
{
    int value = config.GetValue(key, fallback);
    return value >= min && value <= max ? value : throw new ArgumentOutOfRangeException(key);
}
int cores = Get("cores", 4, 1, 64);
int pages = Get("pages", cores, 1, 64);
int queue = Get("queue", 32, 0, 4096);
int waitMs = Get("waitMs", 60_000, 1, 600_000);
int detThreads = Math.Min(4, Environment.ProcessorCount);
if (cores < detThreads) throw new ArgumentException("Set DOTNET_PROCESSOR_COUNT <= cores");
bool fp32 = config.GetValue("fp32", true);
bool fair = config.GetValue("fair", true);
int pixelLimit = Get("pixelLimit", 0, 0, int.MaxValue);
int bucketWidth = Get("bucketWidth", 0, 0, 320);
int chunkLines = Get("chunkLines", 1, 1, 32);
int largeLines = Get("largeLines", 0, 0, 3000);
int largeWorkers = Get("largeWorkers", Math.Max(1, cores / 2), 1, cores);
bool planned = bucketWidth > 0 || chunkLines > 1 || largeLines > 0;
int port = Get("port", 5019, 1024, 65535);
builder.WebHost.ConfigureKestrel(k =>
{
    k.Listen(IPAddress.Loopback, port);
    k.Limits.MaxRequestBodySize = 6 * 1024 * 1024;
});
builder.Logging.SetMinimumLevel(LogLevel.Warning);
ThreadPool.GetMinThreads(out var threads, out var io);
ThreadPool.SetMinThreads(Math.Max(threads, 4 * cores + 8), io);

static ConcurrencyLimiter Limit(int count, int queue) => new(new()
{
    PermitLimit = count, QueueLimit = queue, QueueProcessingOrder = QueueProcessingOrder.OldestFirst
});
using var admission = Limit(pages, queue);
// Each admitted page can have at most one outstanding reservation.
using var pixelPool = pixelLimit > 0 ? Limit(pixelLimit, pages * ImageHeader.MaxPixels) : null;
var reservedPixels = new Counter();
// At most one pending decode/detection per active page and one inference per line worker.
using var cpu = Limit(cores, pages * detThreads + cores);
var loader = new ModelLoader(new()
{
    MaxControlledBytes = 1L << 30, MaxCpuConcurrency = cores, MaxSessions = cores * 2,
    CpuKernels = new() { AllowFp32Accumulation = fp32 }
}, adapters: new(fp32 ? V4Fp32.Adapter : PpOcrV4Runtime.Adapter, PpOcrV6Runtime.Adapter));
using var scheduler = loader.CpuScheduler;
var clock = Stopwatch.StartNew();
using var v4 = loader.Load(config["v4"]!);
using var v6 = config["v6"] is string path ? loader.Load(path) : null;
var detectors = new ConcurrentQueue<PpOcrV6Detector>();
for (int i = 0; i < Math.Min(pages, cores / detThreads); ++i)
    detectors.Enqueue(PpOcrV6Runtime.LoadDetector(config["det"]!));
var sessions = Enumerable.Range(0, cores).Select(_ => new Sessions(
#if OCR_V4_FP32
    fp32 ? V4Fp32.Module.CreateRecognitionSession(v4) :
#endif
    v4.CreatePpOcrV4RecSession(), v6 is null ? null : PpOcrV6Runtime.Module.CreateRecognitionSession(v6))).ToArray();
#if OCR_REUSE_RGB
var rgbPool = Environment.GetEnvironmentVariable("OCR_REUSE_RGB") == "1" ? new RgbPagePool(pages) : null;
#endif
var loadMs = clock.Elapsed.TotalMilliseconds;

// One token per page, including pages with thousands of boxes. A worker takes
// the next index and passes the page to the tail before running that index.
var work = Channel.CreateBounded<Page>(pages);

long cancelled = 0, timedOut = 0, rejected = 0;
var pixels = new Counter();
var permits = new Counter();
var workers = sessions.Select(Work).ToArray();
var app = builder.Build();
app.MapGet("/stats", () => new
{
    cores, pages, queue, waitMs, detThreads, fair, fp32, loadMs,
#if OCR_REUSE_RGB
    reuseRgb = rgbPool != null, rgbCapacityBytes = rgbPool?.CapacityBytes ?? 0L, rgbInUse = rgbPool?.InUse ?? 0,
#endif
    pixelLimit, reservedPixels, bucketWidth, chunkLines, largeLines, largeWorkers,
    queued = admission.GetStatistics()!.CurrentQueuedCount,
    active = pages - admission.GetStatistics()!.CurrentAvailablePermits,
    cancelled, rejected, timedOut, pixels, permits,
    reserved = loader.Budget.ReservedBytes, allocated = GC.GetTotalAllocatedBytes(true),
    availableManagedBytes = GC.GetGCMemoryInfo().TotalAvailableMemoryBytes,
    collections = new[] { GC.CollectionCount(0), GC.CollectionCount(1), GC.CollectionCount(2) }
});
app.MapPost("/v1/ocr/document", (Input input, CancellationToken ct) =>
    ProcessPage(input.Model, input.Image, ct));
#if OCR_RAW
var uploads = new Maomi.LLM.Web.OcrUpload();
app.MapPost("/v1/ocr/document/raw", (string model, HttpContext context) =>
    uploads.Read(context.Request, bytes => ProcessPage(model, bytes, context.RequestAborted)));
#endif

async Task<IResult> ProcessPage(string model, ReadOnlyMemory<byte> encoded, CancellationToken ct)
{
    if (encoded.Length is < 1 or > 4194304 ||
        !(model == "v4" || model == "v6" && v6 is not null))
        return Results.BadRequest();
    try
    {
        var start = Stopwatch.GetTimestamp();
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(ct);
        deadline.CancelAfter(waitMs);
        using var admitted = await admission.AcquireAsync(1, deadline.Token);
        if (!admitted.IsAcquired)
        {
            Interlocked.Increment(ref rejected);
            return Results.StatusCode(429);
        }
        double queueMs = Millis(start);
        double headerMs = 0, pixelWaitMs = 0;
        int requested = 0;
        if (pixelPool != null)
        {
            using (await Acquire(1, deadline.Token))
            {
                start = Stopwatch.GetTimestamp();
                requested = ImageHeader.ReadPixels(encoded);
                headerMs = Millis(start);
            }
            if (requested > pixelLimit)
            {
                Interlocked.Increment(ref rejected);
                return Results.StatusCode(StatusCodes.Status413PayloadTooLarge);
            }
            start = Stopwatch.GetTimestamp();
        }
        // Do not hold a CPU permit while waiting for other pages to release pixels.
        using var reservation = pixelPool == null ? null : await pixelPool.AcquireAsync(requested, deadline.Token);
        if (reservation != null)
        {
            pixelWaitMs = Millis(start);
            if (!reservation.IsAcquired) throw new InvalidOperationException("Unexpected pixel queue overflow");
            deadline.Token.ThrowIfCancellationRequested();
        }
        deadline.CancelAfter(Timeout.Infinite);
        using var held = reservation == null ? null : reservedPixels.Add(requested);
        OcrImage image;
#if OCR_REUSE_RGB
        // This lease is inside page/pixel admission and outlives page.Done.
        // Cancellation and inference errors also join all borrowers first.
        using var rgb = rgbPool?.Rent();
#endif
        using (await Acquire(1, ct))
        {
            start = Stopwatch.GetTimestamp();
#if OCR_RAW
            image = rgb != null ? rgb.Decode(encoded.Span, ct) : OcrImage.LoadEncoded(encoded.Span, ct);
#else
            if (!System.Runtime.InteropServices.MemoryMarshal.TryGetArray(encoded, out var segment) ||
                segment.Array == null || segment.Array.Length != encoded.Length) throw new InvalidDataException();
#if OCR_REUSE_RGB
            image = rgb != null ? rgb.Decode(encoded.Span, ct) : OcrImage.Load(segment.Array, ct);
#else
            image = OcrImage.Load(segment.Array, ct);
#endif
#endif
        }
        double decodeMs = Millis(start);
        if (reservation != null && requested != image.Width * image.Height)
            throw new InvalidDataException("Pixel reservation differs from decoded dimensions");
        // OcrImage caps decoded RGB24 at 16 MiB. Admission before decode bounds
        // live page pixels by pages * floor(16 MiB / 3). Crops only borrow views.
        using var live = pixels.Add(image.Width * image.Height);
        IReadOnlyList<PpOcrV6Box> boxes;
        using (await Acquire(detThreads, ct))
        {
            if (!detectors.TryDequeue(out var detector)) throw new InvalidOperationException("Detector budget");
            start = Stopwatch.GetTimestamp();
            try { boxes = detector.Detect(image.AsView(), ct); }
            finally { detectors.Enqueue(detector); }
        }
        double detectMs = Millis(start);
        start = Stopwatch.GetTimestamp();
        int maxWorkers = !fair ? 1 : largeLines > 0 && boxes.Count >= largeLines ? largeWorkers : cores;
        var plan = planned ? new LineSchedule(boxes, bucketWidth, chunkLines, maxWorkers) : null;
        var page = new Page(image, boxes, model, ct, plan);
        if (boxes.Count > 0)
        {
            Submit(page);
            // Never free the page slot until every worker has stopped reading.
            await page.Done.Task;
        }
        double recognitionMs = Millis(start);
        int wide = boxes.Count(b => b.Width * 48 > b.Height * 320);
        if (planned || reservation != null)
            return Results.Ok(new { model, queueMs, decodeMs, detectMs, recognitionMs, wide, page.Lines,
                headerMs, pixelWaitMs, chunks = plan?.Chunks ?? boxes.Count, moved = plan?.Moved ?? 0,
                workerLimit = maxWorkers, peakWorkers = plan?.PeakWorkers });
        return Results.Ok(new { model, queueMs, decodeMs, detectMs, recognitionMs, wide, page.Lines });
    }
    catch (OperationCanceledException) when (ct.IsCancellationRequested)
    {
        Interlocked.Increment(ref cancelled);
        return Results.StatusCode(499);
    }
    catch (OperationCanceledException)
    {
        Interlocked.Increment(ref timedOut);
        return Results.StatusCode(504);
    }
    catch (Exception e) when (e is ArgumentException or InvalidDataException or
        EngineException { Code: EngineError.InputLimitExceeded })
    {
        return Results.BadRequest();
    }
}
app.MapPost("/stop", (IHostApplicationLifetime lifetime) => lifetime.StopApplication());
try { await app.RunAsync(); }
finally
{
    work.Writer.Complete();
    await Task.WhenAll(workers);
#if OCR_REUSE_RGB
    rgbPool?.Dispose();
#endif
    foreach (var pair in sessions) { pair.V4.Dispose(); pair.V6?.Dispose(); }
    foreach (var detector in detectors) detector.Dispose();
    v4.Dispose();
    v6?.Dispose();
    Console.WriteLine($"Released: sessions={loader.Budget.ActiveSessions}, reserved={loader.Budget.ReservedBytes}, pixels={pixels.Current}, permits={permits.Current}");
}

static double Millis(long start) => Stopwatch.GetElapsedTime(start).TotalMilliseconds;
async ValueTask<IDisposable> Acquire(int count, CancellationToken ct)
{
    var lease = await cpu.AcquireAsync(count, ct);
    if (!lease.IsAcquired) throw new InvalidOperationException("Unexpected CPU queue overflow");
    return permits.Add(count, lease);
}

void Submit(Page page)
{
    if (!work.Writer.TryWrite(page)) throw new InvalidOperationException("More tokens than pages");
}

async Task Work(Sessions pair)
{
    await foreach (Page page in work.Reader.ReadAllAsync())
    {
        var plan = page.Plan;
        var (start, end, submit) = page.Take(fair);
        if (submit) Submit(page);
        try
        {
            if (Volatile.Read(ref page.Error) is not null) continue;
            page.Token.ThrowIfCancellationRequested();
            using var lease = await Acquire(1, page.Token);
            for (int position = start; position < end; ++position)
            {
                page.Token.ThrowIfCancellationRequested();
                int index = plan?.Index(position) ?? position;
                var b = page.Boxes[index];
                var crop = page.Image.Crop(b.X, b.Y, b.Width, b.Height);
                var result = (page.Model == "v4" ? pair.V4 : pair.V6!).Run(LineFit.Prepare(crop), page.Token);
                page.Lines[index] = new(b, result.Text, result.MeanConfidence);
            }
        }
        catch (Exception e) { Interlocked.CompareExchange(ref page.Error, e, null); }
        finally
        {
            if (plan != null ? plan.Finish() : !fair && end < page.Lines.Length) Submit(page);
            if (Interlocked.Add(ref page.Remaining, start - end) == 0)
            {
                if (page.Error is not null) page.Done.TrySetException(page.Error);
                else page.Done.TrySetResult();
            }
        }
    }
}

sealed record Sessions(IOcrRecognitionSession V4, IOcrRecognitionSession? V6);
sealed record Input(string Model, byte[] Image);
sealed record Line(PpOcrV6Box Box, string Text, float Confidence);
sealed class Page(OcrImage image, IReadOnlyList<PpOcrV6Box> boxes, string model, CancellationToken token, LineSchedule? plan)
{
    public readonly LineSchedule? Plan = plan;
    public readonly OcrImage Image = image;
    public readonly IReadOnlyList<PpOcrV6Box> Boxes = boxes;
    public readonly string Model = model;
    public readonly CancellationToken Token = token;
    public readonly Line[] Lines = new Line[boxes.Count];
    public readonly TaskCompletionSource Done = new(TaskCreationOptions.RunContinuationsAsynchronously);
    private int _next;
    public int Remaining = boxes.Count;
    public Exception? Error;

    public (int Start, int End, bool Submit) Take(bool parallel)
    {
        if (Plan != null) return Plan.Take();
        int start = _next++;
        return (start, _next, parallel && _next < Lines.Length);
    }
}

sealed class Counter
{
    private int _current, _peak;
    public int Current => Volatile.Read(ref _current);
    public int Peak => Volatile.Read(ref _peak);
    public IDisposable Add(int count, IDisposable? lease = null)
    {
        int value = Interlocked.Add(ref _current, count);
        int peak;
        while ((peak = Peak) < value && Interlocked.CompareExchange(ref _peak, value, peak) != peak) { }
        return new Release(this, count, lease);
    }
    private sealed class Release(Counter owner, int count, IDisposable? lease) : IDisposable
    {
        public void Dispose()
        {
            Interlocked.Add(ref owner._current, -count);
            lease?.Dispose();
        }
    }
}
