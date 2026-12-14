using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.Oxr;

internal static partial class Validation
{
    private static async Task Lifecycle(ModelLoader loader, LoadedModel model, InferenceRuntime runtime, string assets)
    {
        string directory = Path.Combine(assets, "tiny32"); using var json = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "reference.json")));
        var request = Request(directory, json.RootElement, true);
        var limits = new OxrSessionOptions { MaxImagePixels = 1024, MaxContextTokens = 256, MaxGeneratedTokens = 128 };
        await using var controlled = new InferenceRuntime(loader.Budget, new() { WorkerCount = 1, MaxSessions = 8,
            MaxWorkspaceBytes = OxrRuntime.WorkspaceBytes(limits), MaxOperationStateBytes = OxrRuntime.OperationStateBytes(limits) });
        runtime = controlled;
        InvalidInputs();
        var observer = new GateObserver(); await using var a = runtime.CreateOxrSession(model, limits, observer: observer);
        await using var b = runtime.CreateOxrSession(model, limits);
        // One worker is held at preprocessing, allowing deterministic queue cancellation and Busy checks.
        observer.Block("patches"); var first = a.Submit(request); await observer.WaitEntered();
        Reject(() => a.Submit(request), EngineError.SessionBusy);
        using (var cancellation = new CancellationTokenSource())
        {
            var second = b.Submit(request, cancellationToken: cancellation.Token); cancellation.Cancel();
            var cancelled = await second.Completion; Check(cancelled.Status == InferenceTaskStatus.Cancelled && cancelled.Output is null, "Queued cancellation.");
        }
        first.Cancel(); observer.Release(); await Status(first, InferenceTaskStatus.Cancelled); observer.Clear();
        Check(a.Snapshot.CachedTokenCount == 0 && b.Snapshot.CachedTokenCount == 0, "Cancelled cache rollback.");
        foreach (string stage in new[] { "preprocess", "patches", "vision", "text", "logits", "publish" })
        {
            observer.Block(stage); var task = a.Submit(request); await observer.WaitEntered(); task.Cancel(); observer.Release();
            await Status(task, InferenceTaskStatus.Cancelled); observer.Clear();
            Check(a.Snapshot.CachedTokenCount == 0 && !a.Snapshot.Busy, "Stage cancellation rollback: " + stage);
        }
        observer.ThrowAt = "vision"; await Status(a.Submit(request), InferenceTaskStatus.Failed); observer.Clear();
        Check(a.Snapshot.CachedTokenCount == 0, "Exceptional KV rollback.");
        observer.Block("patches"); var timeout = a.Submit(request, new() { Timeout = TimeSpan.FromMilliseconds(40) });
        await observer.WaitEntered(); await Task.Delay(80); observer.Release(); await Status(timeout, InferenceTaskStatus.TimedOut); observer.Clear();
        // Independent sessions share one loaded model; IDs/results/cache must remain associated.
        var ta = a.Submit(request); var tb = b.Submit(request); await Status(ta, InferenceTaskStatus.Completed); await Status(tb, InferenceTaskStatus.Completed);
        Check(ta.Snapshot.SessionId != tb.Snapshot.SessionId && ta.Snapshot.ModelInstanceId == tb.Snapshot.ModelInstanceId, "Concurrent identity association.");
        var independent = (await ta.Completion).Output!; int firstId = independent.GeneratedTokenIds[0];
        // An independent image is explicitly rejected while old image KV is committed.
        await Status(a.Submit(request), InferenceTaskStatus.Failed); a.ResetSession(); b.ResetSession();
        Check(independent.GeneratedTokenIds[0] == firstId, "Result changed after task/reset.");
        await GrayParity(runtime, model, limits);
        await using (var limited = runtime.CreateOxrSession(model, limits with { MaxGeneratedTokens = 1 }))
            Reject(() => limited.Submit(request), EngineError.InputLimitExceeded);
        await using (var smallRuntime = new InferenceRuntime(loader.Budget, new() { MaxWorkspaceBytes = 1 }))
        {
            await using var session = smallRuntime.CreateOxrSession(model, limits);
            long before = loader.Budget.ReservedBytes; Reject(() => session.Submit(request), EngineError.BudgetExceeded);
            Check(loader.Budget.ReservedBytes == before && smallRuntime.RetainedInputBytes == 0, "Admission rollback.");
        }
        observer.Block("patches"); var closing = a.Submit(request); await observer.WaitEntered();
        var closed = a.DisposeAsync().AsTask(); observer.Release(); await closed; await Status(closing, InferenceTaskStatus.Cancelled); observer.Clear();
        Check(a.Snapshot.Closing && !a.Snapshot.Busy, "Close release.");
        Console.WriteLine("PASS lifecycle ownership Gray8/RGB24/padding concurrent/Busy queue/stage-cancel exception timeout close limits rollback");
    }
    private static async Task ModelLease(ModelLoader loader, LoadedModel model, InferenceRuntime runtime, string assets)
    {
        string directory = Path.Combine(assets, "tiny32"); using var json = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(directory, "reference.json")));
        var request = Request(directory, json.RootElement, true); var observer = new GateObserver();
        var limits = new OxrSessionOptions { MaxImagePixels = 1024, MaxContextTokens = 256, MaxGeneratedTokens = 128 };
        await using var session = runtime.CreateOxrSession(model, limits, observer: observer);
        observer.Block("patches"); var task = session.Submit(request); await observer.WaitEntered();
        model.Dispose(); Check(loader.Budget.ReservedBytes > 3068756432, "Model mapping released with active lease.");
        Reject(() => runtime.CreateOxrSession(model, limits), EngineError.ModelClosing);
        observer.Release(); await Status(task, InferenceTaskStatus.Completed); observer.Clear();
        Console.WriteLine("PASS early-model-disposal existing task lease remains valid; new session rejected");
    }
    private static void Reject(Action action, EngineError expected)
    { try { action(); } catch (EngineException e) when (e.Code == expected) { return; } throw new InvalidDataException("Expected error " + expected); }
    private static async Task Status(InferenceTask<OxrDocumentResult> task, InferenceTaskStatus expected)
    { var done = await task.Completion.WaitAsync(TimeSpan.FromMinutes(2)); Check(done.Status == expected && (expected == InferenceTaskStatus.Completed || done.Output is null), $"Expected {expected}, got {done.Status}/{done.Error}."); }
    private static void InvalidInputs()
    {
        int rejects = 0;
        void RejectImage(Action action) { try { action(); } catch (Exception e) when (e is ArgumentException or EngineException or OverflowException) { rejects++; return; } throw new InvalidDataException("Invalid image accepted."); }
        RejectImage(() => OxrRequest.CopyFrom(default));
        RejectImage(() => { var image = new ImageView(new byte[20], 8, 8, 8, ImagePixelFormat.Gray8); _ = OxrRequest.CopyFrom(image); });
        RejectImage(() => { var image = new ImageView(new byte[64], 8, 8, 7, ImagePixelFormat.Gray8); _ = OxrRequest.CopyFrom(image); });
        RejectImage(() => { var image = new ImageView(new byte[64], 8, 8, 8, (ImagePixelFormat)2); _ = OxrRequest.CopyFrom(image); });
        RejectImage(() => { var image = new ImageView(new byte[64], 8, 8, 8, ImagePixelFormat.Gray8); _ = OxrRequest.CopyFrom(image, maxSnapshotBytes: 63); });
        RejectImage(() => { var image = new ImageView(new byte[64], 8, 8, 8, ImagePixelFormat.Gray8); _ = OxrRequest.CopyFrom(image, minPixels: 262145, maxPixels: 262144); });
        RejectImage(() => { var image = new ImageView(new byte[64], int.MaxValue, 1, int.MaxValue, ImagePixelFormat.Gray8); _ = OxrRequest.CopyFrom(image); });
        Check(rejects == 7, "Invalid input coverage.");
        using var cancelled = new CancellationTokenSource(); cancelled.Cancel();
        try { var image = new ImageView(new byte[1024], 32, 32, 32, ImagePixelFormat.Gray8); _ = OxrRequest.CopyFrom(image, cancellationToken: cancelled.Token); }
        catch (OperationCanceledException) { return; }
        throw new InvalidDataException("Cancelled snapshot accepted.");
    }
    private static OxrRequest GrayRequest(bool gray)
    {
        int bpp = gray ? 1 : 3, stride = 32 * bpp + 9; byte[] pixels = new byte[stride * 32 + 10000]; Array.Fill(pixels, (byte)233);
        for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) for (int c = 0; c < bpp; c++) pixels[y * stride + x * bpp + c] = (byte)((x * 7 + y * 3) % 256);
        var image = new ImageView(pixels, 32, 32, stride, gray ? ImagePixelFormat.Gray8 : ImagePixelFormat.Rgb24);
        var request = OxrRequest.CopyFrom(image, maxNewTokens: 1, minPixels: 1024, maxPixels: 1024); Array.Fill(pixels, (byte)9); return request;
    }
    private static async Task GrayParity(InferenceRuntime runtime, LoadedModel model, OxrSessionOptions limits)
    {
        var trace = new Capture(); await using var session = runtime.CreateOxrSession(model, limits, observer: trace);
        var gray = await session.Submit(GrayRequest(true)).Completion; Check(gray.Status == InferenceTaskStatus.Completed, "Gray execution."); float[] expected = trace.Pixels!;
        session.ResetSession(); var rgb = await session.Submit(GrayRequest(false)).Completion;
        Check(rgb.Status == InferenceTaskStatus.Completed && trace.Pixels!.SequenceEqual(expected) && gray.Output!.GeneratedTokenIds.SequenceEqual(rgb.Output!.GeneratedTokenIds), "Gray/RGB pixel/token equivalence.");
    }
    private sealed class Capture : OxrObserver
    { internal float[]? Pixels; public override void Patches(ReadOnlySpan<float> values, int h, int w) => Pixels = values.ToArray(); }
    private sealed class GateObserver : OxrObserver
    {
        private readonly ManualResetEventSlim _entered = new(false), _release = new(false);
        private string? _stage; internal string? ThrowAt;
        internal void Block(string stage) { _stage = stage; _entered.Reset(); _release.Reset(); }
        internal async Task WaitEntered() { for (int i = 0; i < 1200 && !_entered.IsSet; i++) await Task.Delay(25); Check(_entered.IsSet, "Observer gate not reached: " + _stage); }
        internal void Release() => _release.Set();
        internal void Clear() { _stage = null; ThrowAt = null; _release.Set(); }
        private void At(string stage) { if (ThrowAt == stage) throw new InvalidDataException("Injected observer exception."); if (_stage == stage) { _entered.Set(); Check(_release.Wait(TimeSpan.FromSeconds(40)), "Gate release timeout."); } }
        public override void PreprocessRow(int row) { if (row == 0) At("preprocess"); }
        public override void Patches(ReadOnlySpan<float> values, int h, int w) => At("patches");
        public override void VisionHidden(int layer, ReadOnlySpan<float> values) { if (layer == 0) At("vision"); }
        public override void TextHidden(int step, int layer, ReadOnlySpan<float> values) { if (step == 0 && layer == 1) At("text"); }
        public override void Logits(int step, ReadOnlySpan<float> values) => At("logits");
        public override void BeforePublish() => At("publish");
    }
}
