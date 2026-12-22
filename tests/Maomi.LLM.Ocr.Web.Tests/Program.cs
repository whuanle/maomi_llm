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

Console.WriteLine("OCR admission passed: saturation, timeout, disconnect, disable, mixed CPU budget, recovery.");
