using Inference.PublicConsumer;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.State;

int cycles = 1;
if (args.Length != 0 && (args.Length != 2 || args[0] != "--cycles" || !int.TryParse(args[1], out cycles) || cycles is < 1 or > 1000)) return 2;
string temporaryRoot = Path.TrimEndingDirectorySeparator(Path.GetFullPath(Path.GetTempPath())) + Path.DirectorySeparatorChar;
string directory = Path.GetFullPath(Path.Combine(temporaryRoot, $"maomi-inference-public-{Guid.NewGuid():N}"));
Directory.CreateDirectory(directory);
try
{
    string path = Path.Combine(directory, "probe.gguf"); ProbeModel.Write(path);
    var adapter = new ProbeAdapter();
    var loader = new ModelLoader(new() { MaxControlledBytes = 128L * 1024 * 1024, MaxSessions = 16, MaxCpuConcurrency = 2 }, adapters: new ModelAdapterRegistry(adapter));
    using var model = loader.Load(path);
    await using (var runtime = new InferenceRuntime(loader.Budget, new()
    {
        WorkerCount = 2, MaxQueuedTasks = 4, MaxSessions = 8, MaxRetainedInputBytes = 8192,
        StreamBufferCapacity = 8, MaxDeltaChars = 64, MaxTerminalRecords = 8
    }))
    {
        InferenceTaskId oldest = default;
        for (int cycle = 0; cycle < cycles; cycle++)
        {
            await using var a = runtime.CreateSession(model, adapter, new ProbeProgram(), new() { ConversationId = "a", KvCacheLayout = new(2, 1, 2, 32, KvCacheElementType.Float32, 2) });
            await using var b = runtime.CreateSession(model, adapter, new ProbeProgram(), new() { ConversationId = "b", KvCacheLayout = new(2, 1, 2, 32, KvCacheElementType.Float32, 2) });
            Require(a.Snapshot.SessionId != b.Snapshot.SessionId && a.Snapshot.SequenceId != b.Snapshot.SequenceId, "Session identities collided.");
            Require(a.Snapshot.ModelInstanceId == model.InstanceId && b.Snapshot.ModelInstanceId == model.InstanceId, "Loaded weights were not shared.");
            using var entered = new ManualResetEventSlim(); using var release = new ManualResetEventSlim();
            var first = a.Submit(new(100, 5, entered, release), new() { ExpectedRevision = 0, Streaming = true, RequestId = "a1" });
            if (cycle == 0) oldest = first.TaskId;
            try
            {
                Require(entered.Wait(TimeSpan.FromSeconds(15)), "First task never entered its second step.");
                bool busy = false;
                try { a.Submit(new(999, 1)); } catch (EngineException ex) when (ex.Code == EngineError.SessionBusy) { busy = true; }
                Require(busy, "Concurrent session writer admitted.");
                var second = b.Submit(new(1000, 3), new() { ExpectedRevision = 0, Streaming = true, RequestId = "b1" });
                Require(first.Snapshot.TaskId != second.Snapshot.TaskId, "Task identities collided.");
                var result = await second.Completion.WaitAsync(TimeSpan.FromSeconds(15));
                Require(result.Status == InferenceTaskStatus.Completed && result.Output is { FirstToken: 1000, ComputedTokens: 3, WeightSum: 36 }, "Independent session KV/output failed.");
                Require(b.Snapshot.Revision == 1 && b.Snapshot.CachedTokenCount == 3, "Successful task did not commit.");
                await CheckEvents(second, b.Snapshot.SessionId);
                first.Cancel();
                Require(!first.Completion.IsCompleted, "Running cancel released before the synchronous step returned.");
            }
            finally { release.Set(); }
            var cancelled = await first.Completion.WaitAsync(TimeSpan.FromSeconds(15));
            Require(cancelled.Status == InferenceTaskStatus.Cancelled && a.Snapshot.Revision == 0 && a.Snapshot.CachedTokenCount == 0, "Cancelled task committed partial KV.");
            await CheckEvents(first, a.Snapshot.SessionId);
            var recovered = a.Submit(new(200, 2), new() { ExpectedRevision = 0 });
            var recoveredResult = await recovered.Completion.WaitAsync(TimeSpan.FromSeconds(15));
            Require(recoveredResult.Status == InferenceTaskStatus.Completed && recoveredResult.Output is { FirstToken: 200, ComputedTokens: 2, WeightSum: 36 }, "Cancelled session failed recovery.");
            var continuation = a.Submit(new(300, 1), new() { ExpectedRevision = 1 });
            var continued = await continuation.Completion.WaitAsync(TimeSpan.FromSeconds(15));
            Require(continued.Status == InferenceTaskStatus.Completed && continued.Output is { FirstToken: 200, ComputedTokens: 3 }, "Committed KV was not reused.");
        }
        Require(runtime.TerminalRecordCount <= 8 && runtime.ActiveTaskCount == 0 && runtime.RetainedInputBytes == 0, "Task retention/admission resources escaped bounds.");
        if (cycles > 2) Require(!runtime.TryGetTask(oldest, out _) && !runtime.Cancel(oldest), "Expired task was treated as active.");
        await using (var slow = runtime.CreateSession(model, adapter, new ProbeProgram(), new() { KvCacheLayout = new(2, 1, 2, 32, KvCacheElementType.Float32, 2) }))
        {
            var oldSequence = slow.Snapshot.SequenceId;
            var overflow = slow.Submit(new(500, 20), new() { Streaming = true });
            var result = await overflow.Completion.WaitAsync(TimeSpan.FromSeconds(15));
            Require(result.Status != InferenceTaskStatus.Completed && result.Error?.Reason == InferenceFailureReason.SlowConsumer, "Slow consumer was neither bounded nor reported.");
            Require(slow.Snapshot.Revision == 0 && slow.Snapshot.CachedTokenCount == 0, "Stream overflow committed partial KV.");
            await CheckEvents(overflow, slow.Snapshot.SessionId);
            slow.ResetSession();
            Require(slow.Snapshot.SequenceId != oldSequence && slow.Snapshot.Revision == 1, "Reset reused an old sequence identity.");
            var reset = await slow.Submit(new(600, 1), new() { ExpectedRevision = 1 }).Completion.WaitAsync(TimeSpan.FromSeconds(15));
            Require(reset.Status == InferenceTaskStatus.Completed && reset.Output?.FirstToken == 600, "Stream overflow/reset failed recovery.");
        }
        await using (var retained = runtime.CreateSession(model, adapter, new ProbeProgram(), new() { KvCacheLayout = new(2, 1, 2, 32, KvCacheElementType.Float32, 2) }))
        {
            model.Dispose();
            var result = await retained.Submit(new(700, 1)).Completion.WaitAsync(TimeSpan.FromSeconds(15));
            Require(result.Status == InferenceTaskStatus.Completed && result.Output?.WeightSum == 36 && adapter.Disposals == 0, "Model close invalidated an existing runtime lease.");
        }
    }
    model.Dispose();
    Require(adapter.Disposals == 1 && loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0, "Public model/session/task resources leaked.");
    Require(loader.CpuScheduler.ActiveCompute == 0 && loader.CpuScheduler.QueuedOperations == 0, "Compute permits leaked.");
    loader.CpuScheduler.Execute(static _ => { }); loader.CpuScheduler.Dispose();
    using (var exclusive = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.None)) Require(exclusive.Length > 0, "Model file not released.");
    Console.WriteLine($"PASS public inference cycles={cycles} tasks={cycles * 4 + 3} constants_disposed={adapter.Disposals} reserved=0 sessions=0 dynamic_code={System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported}");
    return 0;
}
catch (Exception error) { Console.Error.WriteLine($"FAIL {error}"); return 1; }
finally
{
    if (!directory.StartsWith(temporaryRoot, StringComparison.OrdinalIgnoreCase) || new DirectoryInfo(directory).LinkTarget is not null)
        throw new InvalidOperationException("Refusing cleanup outside the generated temporary directory.");
    Directory.Delete(directory, recursive: true);
}

static void Require(bool condition, string message) { if (!condition) throw new InvalidDataException(message); }
static async Task CheckEvents<T>(InferenceTask<T> task, InferenceSessionId session)
{
    long index = -1; int terminal = 0;
    using var deadline = new CancellationTokenSource(TimeSpan.FromSeconds(15));
    await foreach (var item in task.Events.WithCancellation(deadline.Token))
    {
        Require(item.TaskId == task.Snapshot.TaskId && item.SessionId == session && item.EventIndex > index, "Event identity/order mismatch.");
        index = item.EventIndex;
        if (item.IsTerminal) terminal++;
    }
    Require(terminal == 1, "Missing/duplicate terminal event.");
}
