using Maomi.LLM.Web;

static OcrDispatcher Create(int capacity = 1, int timeoutMs = 5000) =>
    new(new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?>
    {
        ["MAOMI_OCR_QUEUE"] = capacity.ToString(),
        ["MAOMI_OCR_QUEUE_MS"] = timeoutMs.ToString()
    }).Build());

static void Check(bool ok, string reason)
{
    if (!ok) throw new InvalidOperationException(reason);
}

static async Task Status(Task<IResult> result, int expected)
{
    var code = ((IStatusCodeHttpResult)await result.WaitAsync(TimeSpan.FromSeconds(10))).StatusCode;
    Check(expected == code, $"Expected {expected}, received {code}");
}

static IResult Echo() => Results.Ok();
static IResult Unexpected() => throw new InvalidOperationException("Stale callback was invoked.");

using var dispatcher = Create();
Check(!dispatcher.ReuseTinyRgb, "Borrowed decoding must be opt-in.");
foreach (string setting in new[] { "0", "1", "-1", "2", "bad" })
{
    var config = new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?>
    {
        ["MAOMI_OCR_TINY_REUSE_RGB"] = setting
    }).Build();
    try
    {
        using var configured = new OcrDispatcher(config);
        Check(setting is "0" or "1" && configured.ReuseTinyRgb == (setting == "1"), "Unexpected RGB policy.");
    }
    catch (InvalidOperationException ex) when (setting is not ("0" or "1") &&
        ex.Message.StartsWith("MAOMI_OCR_TINY_REUSE_RGB", StringComparison.Ordinal)) { }
}
using var model = new SemaphoreSlim(0, 1);
using var next = new SemaphoreSlim(1, 1);
using var unloaded = new CancellationTokenSource();
var pending = dispatcher.Run(new DefaultHttpContext(), model, unloaded.Token, false, Unexpected);
Check(!pending.IsCompleted, "Occupied model admitted two requests.");
await Status(dispatcher.Run(new DefaultHttpContext(), model, default, false, Unexpected), 429);
await Status(dispatcher.Run(new DefaultHttpContext(), next, default, true, Echo), 200);
unloaded.Cancel();
await Status(pending, 409);

using var disconnected = new CancellationTokenSource();
var client = new DefaultHttpContext { RequestAborted = disconnected.Token };
pending = dispatcher.Run(client, model, default, false, Unexpected);
disconnected.Cancel();
try
{
    await pending;
    throw new InvalidOperationException("Client cancellation was ignored.");
}
catch (OperationCanceledException) when (disconnected.IsCancellationRequested) { }

using var deadline = Create(timeoutMs: 20);
var timedOut = new DefaultHttpContext();
await Status(deadline.Run(timedOut, model, default, false, Unexpected), 504);
Check(timedOut.Response.Headers.ContainsKey("X-Maomi-Queue-Ms"), "Queue timing missing.");

using var noQueue = Create(capacity: 0);
await Status(noQueue.Run(new DefaultHttpContext(), model, default, false, Unexpected), 429);
model.Release();
await Status(noQueue.Run(new DefaultHttpContext(), model, default, false, Echo), 200);

// One detector uses the entire PP-OCR budget. Verify that a different
// recognizer waits and that cancelling its wait releases its exclusive gate.
using var started = new ManualResetEventSlim();
using var finish = new ManualResetEventSlim();
var detection = Task.Run(() => dispatcher.Run(new DefaultHttpContext(), model, default, true, () =>
{
    started.Set();
    if (!finish.Wait(TimeSpan.FromSeconds(10))) throw new TimeoutException();
    return Results.Ok();
}));
Check(started.Wait(TimeSpan.FromSeconds(10)), "Detector did not start.");
using var removed = new CancellationTokenSource();
var other = dispatcher.Run(new DefaultHttpContext(), next, removed.Token, false, Unexpected);
Check(!other.IsCompleted, "Mixed work exceeded CPU budget.");
removed.Cancel();
await Status(other, 409);
Check(next.CurrentCount == 1, "Cancelled wait retained the model.");
var retry = dispatcher.Run(new DefaultHttpContext(), next, default, false, Echo);
Check(!retry.IsCompleted, "CPU permit released too early.");
finish.Set();
await Status(detection, 200);
await Status(retry, 200);

try
{
    await dispatcher.Run(new DefaultHttpContext(), next, default, true, () => throw new InvalidDataException());
    throw new InvalidOperationException("Callback exception was swallowed.");
}
catch (InvalidDataException) { }
await Status(dispatcher.Run(new DefaultHttpContext(), next, default, true, Echo), 200);
Check(model.CurrentCount == 1 && next.CurrentCount == 1, "A session is still locked.");

if (Environment.ProcessorCount > 1)
{
    // An idle pool may borrow every spare permit. Under mixed load the
    // second callback is unavailable and a page still gets one worker.
    using var busy = new ManualResetEventSlim();
    using var release = new ManualResetEventSlim();
    await Status(dispatcher.Run(new DefaultHttpContext(), model, default, false, Unexpected, Echo), 200);
    var line = Task.Run(() => dispatcher.Run(new DefaultHttpContext(), model, default, false, () =>
    {
        busy.Set();
        if (!release.Wait(TimeSpan.FromSeconds(10))) throw new TimeoutException();
        return Results.Ok();
    }));
    Check(busy.Wait(TimeSpan.FromSeconds(10)), "Recognizer did not start.");
    try { await Status(dispatcher.Run(new DefaultHttpContext(), next, default, false, Echo, Unexpected), 200); }
    finally { release.Set(); }
    await Status(line, 200);
    await Status(dispatcher.Run(new DefaultHttpContext(), model, default, false, Unexpected, Echo), 200);
}

Console.WriteLine("OCR admission passed: saturation, timeout, disconnect, disable, mixed CPU budget, recovery.");

static HttpRequest Body(long? length, string type = "image/jpeg")
{
    var request = new DefaultHttpContext().Request;
    request.ContentType = type;
    request.ContentLength = length;
    request.Body = new MemoryStream([1, 2, 3]);
    return request;
}

var scratch = new TestPool();
var upload = new OcrUpload(1, scratch);
static Task<IResult> Reject(ReadOnlyMemory<byte> _) => throw new Exception("Unexpected invocation.");
await Status(upload.Read(Body(null), Reject), 411);
await Status(upload.Read(Body(0), Reject), 400);
await Status(upload.Read(Body((4 << 20) + 1), Reject), 413);
await Status(upload.Read(Body(3, "application/json"), Reject), 415);
Check(scratch.Rents == 0, "Rejected input rented storage.");
await Status(upload.Read(Body(4), Reject), 400);
Check(scratch.Returns == 1, "Short read leaked the buffer.");
var uploadCompletion = new TaskCompletionSource<IResult>(TaskCreationOptions.RunContinuationsAsynchronously);
var uploadStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
var firstUpload = upload.Read(Body(3), async data =>
{
    uploadStarted.SetResult();
    var result = await uploadCompletion.Task;
    Check(data.Span.SequenceEqual(new byte[] { 1, 2, 3 }), "Stale or overlong upload.");
    return result;
});
await uploadStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
await Status(upload.Read(Body(3), Reject), 429);
Check(scratch.Returns == 1, "The detector is still borrowing its input.");
uploadCompletion.SetResult(Results.Ok());
await Status(firstUpload, 200);
try
{
    await upload.Read(Body(3), _ => throw new InvalidDataException());
    throw new InvalidOperationException("Expected consumer failure.");
}
catch (InvalidDataException) { }
using (var cancelledUpload = new CancellationTokenSource())
{
    var req = Body(3);
    req.HttpContext.RequestAborted = cancelledUpload.Token;
    req.Body = new CancelBody(cancelledUpload);
    try
    {
        await upload.Read(req, Reject);
        throw new InvalidOperationException("Aborted upload reached the consumer.");
    }
    catch (OperationCanceledException) when (cancelledUpload.IsCancellationRequested) { }
}
await Status(upload.Read(Body(3, "application/octet-stream"), _ => Task.FromResult(Results.Ok())), 200);
Check(scratch.Rents == 5 && scratch.Returns == 5, "Outstanding or duplicated lease.");
Console.WriteLine("OCR binary upload passed: bounds, slot limit, short read, cancellation, clearing, reuse.");

sealed class CancelBody(CancellationTokenSource stop) : MemoryStream
{
    public override ValueTask<int> ReadAsync(Memory<byte> buffer, CancellationToken ct = default)
    {
        buffer.Span[0] = 73;
        stop.Cancel();
        return ValueTask.FromCanceled<int>(ct);
    }
}

sealed class TestPool : System.Buffers.ArrayPool<byte>
{
    private readonly byte[] _buffer = new byte[20];
    private int _length;
    public int Rents { get; private set; }
    public int Returns { get; private set; }
    public override byte[] Rent(int minimumLength)
    {
        if (Rents != Returns) throw new InvalidOperationException("Concurrent use of one array.");
        Rents++;
        _length = minimumLength;
        Array.Fill(_buffer, (byte)44);
        return _buffer;
    }
    public override void Return(byte[] array, bool clearArray = false)
    {
        if (_buffer != array || array.AsSpan(0, _length).ContainsAnyExcept((byte)0))
            throw new InvalidOperationException("Image data left in returned storage.");
        Returns++;
    }
}
