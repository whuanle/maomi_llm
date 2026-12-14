using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Ocr;
using Maomi.LLM.Runtime.Models.Ocr.PaddleCtc;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV3;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV4;
using Maomi.LLM.Runtime.Models.Ocr.PpOcrV5;

internal static partial class MultiModelValidation
{
    private static async Task Lifecycle(PaddleCtcModule module, ModelLoader loader, LoadedModel model, InferenceRuntime runtime,
        JsonElement[] cases, OracleObserver observer, InferenceSession<PaddleCtcImageSnapshot, OcrRecResult> session)
    {
        var input = Snapshot(module, cases[0]); string expected = cases[0].GetProperty("text").GetString()!;
        for (int stage = 0; stage < 5; stage++)
        {
            observer.Clear(); using var stop = new CancellationTokenSource(); int current = stage;
            if (stage == 0) stop.Cancel();
            observer.RowAction = row => { if (current == 1 && row == 7) stop.Cancel(); };
            observer.AfterAction = () => { if (current == 2) stop.Cancel(); };
            observer.NodeAction = node => { if (current == 3 && node == 100) stop.Cancel(); };
            observer.PublishAction = () => { if (current == 4) stop.Cancel(); };
            long revision = session.Snapshot.Revision;
            var task = session.Submit(input, cancellationToken: stop.Token);
            var cancelled = await task.Completion;
            Check(cancelled.Status == InferenceTaskStatus.Cancelled && cancelled.Output is null && session.Snapshot.Revision == revision, $"Cancellation stage {stage} committed output.");
            observer.Clear(); Check((await session.Submit(input).Completion).Output!.Text == expected, "Cancellation recovery.");
            runtime.TrimIdleResources(); Check(!session.Snapshot.Busy && runtime.RetainedInputBytes == 0 && loader.CpuScheduler.ActiveCompute == 0, "Cancellation resources.");
        }
        observer.AfterAction = () => throw new InvalidOperationException("deliberate observer failure");
        long beforeFailure = session.Snapshot.Revision;
        var failed = await session.Submit(input).Completion;
        Check(failed.Status == InferenceTaskStatus.Failed && failed.Error?.Reason == InferenceFailureReason.ProgramError && failed.Output is null && session.Snapshot.Revision == beforeFailure, "Exception rollback.");
        observer.Clear(); Check((await session.Submit(input).Completion).Output!.Text == expected, "Exception recovery.");
        // A synchronous wait for worker entry can starve the very worker being tested on a single CPU.
        var entered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using ManualResetEventSlim release = new();
        observer.AfterAction = () => { entered.SetResult(); Check(release.Wait(TimeSpan.FromSeconds(60)), "Timeout gate release."); };
        var timed = session.Submit(input, new() { Timeout = TimeSpan.FromSeconds(1) });
        try
        {
            await entered.Task.WaitAsync(TimeSpan.FromSeconds(10));
            Reject(() => session.Submit(input), EngineError.SessionBusy);
            Check(SpinWait.SpinUntil(() => timed.Snapshot.CancellationRequested, TimeSpan.FromSeconds(10)) && !timed.Completion.IsCompleted, "Timeout released active resources.");
        }
        finally { release.Set(); }
        Check((await timed.Completion).Status == InferenceTaskStatus.TimedOut, "Deadline state."); observer.Clear();
        Check((await session.Submit(input).Completion).Output!.Text == expected, "Deadline recovery.");

        // A distinct one-worker runtime gives deterministic queued cancellation and close behavior.
        await using (var queue = new InferenceRuntime(loader.Budget, new() { WorkerCount = 1, MaxSessions = 2, MaxQueuedTasks = 2, MaxTerminalRecords = 0 }))
        {
            var blockerTrace = new OracleObserver(); entered = new(TaskCreationOptions.RunContinuationsAsynchronously); release.Reset();
            blockerTrace.AfterAction = () => { entered.SetResult(); Check(release.Wait(TimeSpan.FromSeconds(60)), "Queue gate release."); };
            var a = module.CreateSession(queue, model, observer: blockerTrace); var b = module.CreateSession(queue, model);
            var running = a.Submit(input); Task closing;
            try
            {
                await entered.Task.WaitAsync(TimeSpan.FromSeconds(10));
                var queued = b.Submit(input);
                Check(queued.Snapshot.Status == InferenceTaskStatus.Queued, "OCR should be queued."); queued.Cancel();
                Check((await queued.Completion).Status == InferenceTaskStatus.Cancelled && b.Snapshot.Revision == 0, "Queued rollback.");
                var deadline = b.Submit(input, new() { Timeout = TimeSpan.FromMilliseconds(20) });
                Check((await deadline.Completion.WaitAsync(TimeSpan.FromSeconds(10))).Status == InferenceTaskStatus.TimedOut, "Queued timeout.");
                var closeQueued = b.Submit(input); closing = queue.DisposeAsync().AsTask();
                Check((await closeQueued.Completion).Status == InferenceTaskStatus.Cancelled && !closing.IsCompleted, "Close did not cancel queue/join active operation.");
            }
            finally { release.Set(); }
            await closing; Check((await running.Completion).Status == InferenceTaskStatus.Cancelled && queue.SessionCount == 0 && queue.RetainedInputBytes == 0, "Runtime close resources.");
        }
        var program = module.CreateProgram(model);
        foreach (int limit in new[] { 0, 1, 2 })
        {
            await using var limited = new InferenceRuntime(loader.Budget, new()
            {
                MaxSessions = 1, MaxQueuedTasks = 0, MaxTerminalRecords = 0,
                MaxRetainedInputBytes = limit == 0 ? input.RetainedBytes - 1 : 16 * 1024 * 1024,
                MaxWorkspaceBytes = limit == 1 ? program.WorkspaceBytes - 1 : program.WorkspaceBytes,
                MaxOperationStateBytes = limit == 2 ? program.OperationStateBytes - 1 : program.OperationStateBytes
            });
            var limitedSession = module.CreateSession(limited, model); long idle = loader.Budget.ReservedBytes;
            Reject(() => limitedSession.Submit(input), EngineError.BudgetExceeded);
            Check(loader.Budget.ReservedBytes == idle && !limitedSession.Snapshot.Busy && limited.RetainedInputBytes == 0 && limited.ActiveTaskCount == 0, "Admission failure leaked.");
        }
        Guards(module);
        Console.WriteLine($"PASS lifecycle {model.Descriptor.Profile} cancellation_stages=5 exception timeout queue busy close admission recovery resources=0");
    }
    private static void Guards(PaddleCtcModule module)
    {
        try { var image = new ImageView(new byte[7], 7, 1, 7, ImagePixelFormat.Gray8); _ = PaddleCtcImageSnapshot.CopyFrom(in image); throw new InvalidDataException("Direct snapshot aspect overflow admitted."); }
        catch (EngineException e) when (e.Code == EngineError.InputLimitExceeded) { }
        try { ImageView image = default; _ = module.CopyImage(in image); throw new InvalidDataException("Default image admitted."); }
        catch (ArgumentOutOfRangeException) { }
        try { var image = new ImageView(new byte[7], 7, 1, 7, ImagePixelFormat.Gray8); _ = module.CopyImage(in image); throw new InvalidDataException("Aspect overflow admitted."); }
        catch (EngineException e) when (e.Code == EngineError.InputLimitExceeded) { }
        try { var image = new ImageView(new byte[32], 2, 2, 30, ImagePixelFormat.Gray8); _ = module.CopyImage(in image, maxPixelBytes: 3); throw new InvalidDataException("Snapshot cap bypassed."); }
        catch (EngineException e) when (e.Code == EngineError.InputLimitExceeded) { }
    }
    private static async Task CrossFamily(string assets)
    {
        using var zhPins = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(assets, "pp-ocrv3-rec-zh", "pins.json")));
        string v5PinsPath = ModelPins(assets).Single(path => File.ReadAllText(path).Contains("maomippocrv5", StringComparison.Ordinal));
        using var v5Pins = JsonDocument.Parse(File.ReadAllBytes(v5PinsPath));
        using var aOracle = JsonDocument.Parse(File.ReadAllBytes(zhPins.RootElement.GetProperty("oraclePath").GetString()!));
        using var bOracle = JsonDocument.Parse(File.ReadAllBytes(v5Pins.RootElement.GetProperty("oraclePath").GetString()!));
        var aCase = aOracle.RootElement.GetProperty("cases")[0]; var bCase = bOracle.RootElement.GetProperty("cases")[6];
        var loader = Loader();
        try
        {
            using (var aModel = loader.Load(zhPins.RootElement.GetProperty("modelPath").GetString()!))
            using (var bModel = loader.Load(v5Pins.RootElement.GetProperty("modelPath").GetString()!))
            await using (var runtime = new InferenceRuntime(loader.Budget, new() { WorkerCount = 2, MaxSessions = 4, MaxQueuedTasks = 4, MaxTerminalRecords = 0 }))
            {
                var a = runtime.CreatePpOcrV3RecSession(aModel); var b = runtime.CreatePpOcrV5RecSession(bModel);
                var x = a.Submit(Snapshot(PpOcrV3Runtime.Module, aCase)); var y = b.Submit(Snapshot(PpOcrV5Runtime.Module, bCase));
                var results = await Task.WhenAll(x.Completion, y.Completion);
                Check(results[0].Status == InferenceTaskStatus.Completed && results[0].Output!.Text == aCase.GetProperty("text").GetString() && results[1].Status == InferenceTaskStatus.Completed && results[1].Output!.Text == bCase.GetProperty("text").GetString(), "Concurrent different-family/input outputs crossed.");
                Check(x.Snapshot.ModelInstanceId == aModel.InstanceId && y.Snapshot.ModelInstanceId == bModel.InstanceId && x.Snapshot.SessionId == a.SessionId && y.Snapshot.SessionId == b.SessionId, "Cross-family task identity.");
                Reject(() => runtime.CreatePpOcrV5RecSession(aModel), EngineError.UnsupportedProfile);
                aModel.Dispose(); Reject(() => runtime.CreatePpOcrV3RecSession(aModel), EngineError.ModelClosing);
                Check((await a.Submit(Snapshot(PpOcrV3Runtime.Module, aCase)).Completion).Output!.Text == results[0].Output!.Text, "Existing lease failed after owner closed.");
            }
            Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.CpuScheduler.ActiveCompute == 0, "Cross-family final resources.");
            using (var pp4 = loader.Load("artifacts/models/gguf/rec-f32.gguf"))
            using (var session = pp4.CreatePpOcrV4RecSession())
            {
                byte[] raw = File.ReadAllBytes(aCase.GetProperty("rawPath").GetString()!);
                var image = new ImageView(raw, aCase.GetProperty("width").GetInt32(), aCase.GetProperty("height").GetInt32(), aCase.GetProperty("stride").GetInt32(), ImagePixelFormat.Gray8);
                Check(session.Run(in image).Text == "猫咪智能助手", "Original PP4 smoke changed.");
            }
            Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0, "PP4 final resources.");
            Console.WriteLine("PASS cross_family shared_core distinct_inputs identities model_leases wrong_adapter PP4_unchanged resources=0");
        }
        finally { loader.CpuScheduler.Dispose(); }
    }
}
