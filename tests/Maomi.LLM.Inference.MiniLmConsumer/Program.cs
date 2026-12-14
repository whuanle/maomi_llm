using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Runtime.Models.Embedding.MiniLM;

if (args.Length != 1) { Console.Error.WriteLine("Usage: Maomi.LLM.Inference.MiniLmConsumer model.gguf"); return 2; }
try
{
    var loader = new ModelLoader(new() { MaxControlledBytes = 512L * 1024 * 1024, MaxSessions = 2, MaxCpuConcurrency = 2 },
        adapters: new ModelAdapterRegistry(MiniLmEmbeddingRuntime.Adapter));
    using var model = loader.Load(args[0]);
    string[] texts = ["hello world", "猫咪喜欢在阳光下睡觉"];
    float[][] baseline = new float[texts.Length][];
    using (var direct = model.CreateMiniLmEmbeddingSession())
        for (int i = 0; i < texts.Length; i++) baseline[i] = direct.Run(texts[i]).Vector.ToArray();
    var outputs = new List<EmbeddingResult>();
    await using (var runtime = new InferenceRuntime(loader.Budget, new() { WorkerCount = 2, MaxQueuedTasks = 2, MaxSessions = 4, MaxTerminalRecords = 4 }))
    {
        await using var first = runtime.CreateMiniLmEmbeddingSession(model, sessionOptions: new() { ConversationId = "first" });
        await using var second = runtime.CreateMiniLmEmbeddingSession(model, sessionOptions: new() { ConversationId = "second" });
        if (loader.Budget.ActiveSessions != 2) throw new InvalidDataException("Session slots were double counted.");
        long idleBytes = loader.Budget.ReservedBytes;
        using var held = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        // Occupy both CPU permits to force deterministic admission/Busy/cancel checks.
        using var holdersReady = new CountdownEvent(2);
        var holders = Enumerable.Range(0, 2).Select(_ => Task.Run(() => loader.CpuScheduler.Execute(_ =>
        { holdersReady.Signal(); if (!release.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException(); }))).ToArray();
        InferenceTask<EmbeddingResult> cancelled;
        try
        {
            if (!holdersReady.Wait(TimeSpan.FromSeconds(30))) throw new TimeoutException();
            cancelled = first.Submit(texts[0], new() { RequestId = "cancelled" });
            try { first.Submit("busy"); throw new InvalidDataException("Busy accepted."); }
            catch (EngineException e) when (e.Code == EngineError.SessionBusy) { }
            cancelled.Cancel();
            var stopped = await cancelled.Completion.WaitAsync(TimeSpan.FromSeconds(30));
            if (stopped.Status != InferenceTaskStatus.Cancelled || stopped.Output is not null || first.Snapshot.Revision != 0)
                throw new InvalidDataException("Cancelled task published output or advanced revision.");
        }
        finally { release.Set(); await Task.WhenAll(holders); }
        if (runtime.RetainedInputBytes != 0 || runtime.ActiveTaskCount != 0 || loader.Budget.ReservedBytes != idleBytes)
            throw new InvalidDataException("Cancellation allowance leaked.");
        var jobs = new[] { first.Submit(texts[0], new() { RequestId = "first" }), second.Submit(texts[1]) };
        for (int i = 0; i < jobs.Length; i++)
        {
            var result = await jobs[i].Completion.WaitAsync(TimeSpan.FromSeconds(30));
            if (result.Status != InferenceTaskStatus.Completed || result.Output is null || !baseline[i].SequenceEqual(result.Output.Vector))
                throw new InvalidDataException($"Managed MiniLM output differs at request {i}: {result.Error}");
            if (jobs[i].Snapshot.ModelInstanceId != model.InstanceId || jobs[i].Snapshot.TaskId == cancelled.Snapshot.TaskId ||
                !runtime.TryGetTask(jobs[i].Snapshot.TaskId, out var terminal) || terminal?.Status != InferenceTaskStatus.Completed)
                throw new InvalidDataException("Task identity/terminal lookup failed.");
            outputs.Add(result.Output);
        }
        await second.DisposeAsync();
        await using var strict = runtime.CreateMiniLmEmbeddingSession(model, new() { RejectTruncation = true });
        var failed = await strict.Submit(string.Join(' ', Enumerable.Repeat("hello", 255))).Completion;
        if (failed.Status != InferenceTaskStatus.Failed || failed.Error?.Code != EngineError.InputLimitExceeded || strict.Snapshot.Revision != 0)
            throw new InvalidDataException("Strict failure did not roll back.");
        if ((await strict.Submit("hello").Completion).Status != InferenceTaskStatus.Completed) throw new InvalidDataException("Failure recovery failed.");
        if (first.Snapshot.CachedTokenCount != 0 || second.Snapshot.CachedTokenCount != 0) throw new InvalidDataException("Unexpected KV.");
        if (jobs[0].Snapshot.TaskId == jobs[1].Snapshot.TaskId || first.Snapshot.SessionId == second.Snapshot.SessionId)
            throw new InvalidDataException("Concurrent model execution identities collided.");
    }
    model.Dispose();
    if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || loader.CpuScheduler.ActiveCompute != 0)
        throw new InvalidDataException("Managed MiniLM resources leaked.");
    for (int i = 0; i < outputs.Count; i++)
        if (!baseline[i].SequenceEqual(outputs[i].Vector)) throw new InvalidDataException("Returned snapshot did not survive disposal.");
    loader.CpuScheduler.Execute(static _ => { }); loader.CpuScheduler.Dispose();
    Console.WriteLine($"PASS production MiniLM concurrent=2 Busy/cancel/failure/recovery/TaskId passed vectors=identical reserved=0 sessions=0 dynamic_code={System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported}");
    return 0;
}
catch (Exception error) { Console.Error.WriteLine($"FAIL {error}"); return 1; }

