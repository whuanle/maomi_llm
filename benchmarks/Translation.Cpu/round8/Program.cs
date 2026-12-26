using System.Threading.Channels;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.State;
using static Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateTranslationProgram;

static void Check(bool ok, string reason)
{
    if (!ok) throw new InvalidDataException(reason);
}

static void Equal(IndexTranslateTranslationResult expected, IndexTranslateTranslationResult actual)
{
    Check(expected.Text == actual.Text && expected.TokenIds.SequenceEqual(actual.TokenIds) &&
          expected.SourceTokenCount == actual.SourceTokenCount && expected.InputTokenCount == actual.InputTokenCount &&
          expected.ForcedEos == actual.ForcedEos && expected.CacheCount == actual.CacheCount, "Row mismatch");
}

static ChannelReader<Job> Queue(params Job[] jobs)
{
    var queue = Channel.CreateBounded<Job>(jobs.Length);
    foreach (var job in jobs) Check(queue.Writer.TryWrite(job), "Premature backpressure");
    Check(!queue.Writer.TryWrite(new(new("overflow"))), "Queue capacity");
    queue.Writer.Complete();
    return queue.Reader;
}

var loader = new ModelLoader(new() { MaxCpuConcurrency = 2, MaxControlledBytes = 8L << 30 },
    adapters: new(IndexTranslateRuntime.Adapter));
using var scheduler = loader.CpuScheduler;
using (var model = loader.Load(args.Single()))
{
    await using var runtime = model.CreateInferenceRuntime(new()
    {
        WorkerCount = 1, MaxSessions = 3, MaxOperationStateBytes = 110L << 20,
        MaxTerminalRecords = 0, UseDedicatedWorkers = true
    });
    var options = new IndexTranslateTranslationSessionOptions { MaxNewTokens = 2 };
    await using var single = runtime.CreateIndexTranslateTranslationSession(model, options);
    await using var batch = runtime.CreateIndexTranslateTranslationBatchSession(model, options);
    var program = new IndexTranslateTranslationProgram(model,
        options with { ReuseLinearState = true, MaxRetainedLinearStates = 3 });
    var shortRow = new IndexTranslateTranslationRequest("Good morning!");
    var longRow = new IndexTranslateTranslationRequest(
        "When the train pulled into the station after a long delay, many passengers had already missed their connections.");
    var a = (await single.Submit(shortRow).Completion).Output!;
    var b = (await single.Submit(longRow).Completion).Output!;
    Check(a.ForcedEos && b.ForcedEos && a.InputTokenCount < b.InputTokenCount, "Expected two-token forced stops");

    InferenceSession<ChannelReader<Job>, int> Create(int capacity)
        => runtime.CreateSession(model, IndexTranslateRuntime.Adapter, new Rolling(program, capacity),
            new() { KvCacheLayout = new(6, 2, 256, capacity, KvCacheElementType.Float32) });
    int full = a.CacheCount * 2 + b.CacheCount;
    await using (var stream = Create(full))
    {
        Job[] jobs = [new(shortRow), new(longRow), new(shortRow), new(longRow), new(shortRow), new(longRow)];
        var queue = Queue(jobs);
        var first = await stream.Submit(queue).Completion;
        Check(first.Status == InferenceTaskStatus.Completed && first.Output == 3 &&
              stream.Snapshot.CachedTokenCount == full && !jobs[3].Reply.Task.IsCompleted &&
              queue.TryPeek(out var head) && head == jobs[3], "Expected full cache and deferred head");
        stream.ResetSession(0);
        Check(stream.Snapshot.CachedTokenCount == 0, "Reset");
        var second = await stream.Submit(queue).Completion;
        Check(second.Status == InferenceTaskStatus.Completed && second.Output == 2 &&
              stream.Snapshot.CachedTokenCount == a.CacheCount + b.CacheCount &&
              queue.TryPeek(out var last) && last == jobs[5], "Lost deferred row");
        stream.ResetSession(0);
        var third = await stream.Submit(queue).Completion;
        Check(third.Status == InferenceTaskStatus.Completed && third.Output == 1 &&
              stream.Snapshot.CachedTokenCount == b.CacheCount && !queue.TryPeek(out _), "Second reuse");
        for (int i = 0; i < jobs.Length; i++) Equal(i % 2 == 0 ? a : b, await jobs[i].Reply.Task);
        Console.WriteLine($"PASS physical KV {full}/{full}, two resets, mixed prompts {a.InputTokenCount}/{b.InputTokenCount}");
    }

    await using (var stream = Create(3 * program.CacheCapacity))
    {
        using var prefill = new CancellationTokenSource();
        using var decode = new CancellationTokenSource();
        Job[] jobs = [new(shortRow), new(new(" ")), new(new("x", "bad-language")),
            new(new(new string('a', 65537))), new(shortRow, new CancellationToken(true)),
            new(longRow, prefill.Token) { AfterPrefill = prefill.Cancel },
            new(shortRow, decode.Token) { AfterDecode = decode.Cancel }, new(longRow)];
        var done = await stream.Submit(Queue(jobs)).Completion;
        Check(done.Status == InferenceTaskStatus.Completed && done.Output == jobs.Length, "Row isolation");
        Equal(a, await jobs[0].Reply.Task);
        Equal(b, await jobs[7].Reply.Task);
        Check(jobs[1].Reply.Task.Exception?.InnerException is ArgumentException &&
              jobs[2].Reply.Task.Exception?.InnerException is EngineException &&
              jobs[3].Reply.Task.Exception?.InnerException is ArgumentException &&
              jobs.Skip(4).Take(3).All(j => j.Reply.Task.IsCanceled) && prefill.IsCancellationRequested &&
              decode.IsCancellationRequested && jobs[7].Neighbours == 2, "Invalid reply routing");
        Console.WriteLine("PASS queued/prefill/decode cancellation, invalid input and slot reuse");

        stream.ResetSession(0);
        Job[] fault = [new(shortRow), new(longRow) { AfterDecode = () => throw new InvalidOperationException("Injected") },
            new(shortRow), new(longRow)];
        var pending = Queue(fault);
        var failed = await stream.Submit(pending).Completion;
        Check(failed.Status == InferenceTaskStatus.Failed && stream.Snapshot.CachedTokenCount == 0 &&
              fault[1].Reply.Task.Exception != null && fault[2].Reply.Task.Exception != null &&
              !fault[3].Reply.Task.IsCompleted, "Window rollback");
        Equal(a, await fault[0].Reply.Task);
        stream.ResetSession(0);
        var retry = await stream.Submit(pending).Completion;
        Check(retry.Status == InferenceTaskStatus.Completed && retry.Output == 1, "Recovery");
        Equal(b, await fault[3].Reply.Task);
        Console.WriteLine("PASS injected window fault, completed result ownership, recovery");
    }

    var failedBatch = await batch.Submit([shortRow, new(" ")]).Completion;
    Check(failedBatch.Status == InferenceTaskStatus.Failed && failedBatch.Output == null &&
          batch.Snapshot.CachedTokenCount == 0, "Atomic failure rollback");
    var active = batch.Submit([shortRow, longRow]);
    Check(active.Cancel(), "Cancellation admission");
    var stopped = await active.Completion;
    Check(stopped.Status == InferenceTaskStatus.Cancelled && stopped.Output == null &&
          batch.Snapshot.CachedTokenCount == 0, "Atomic cancellation rollback");
    var success = await batch.Submit([longRow, shortRow]).Completion;
    Check(success.Status == InferenceTaskStatus.Completed && success.Output?.Count == 2, "Atomic recovery");
    Equal(b, success.Output![0]);
    Equal(a, success.Output[1]);
    Console.WriteLine("PASS public batch rollback, cancellation and order");
}
Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 &&
      scheduler.ActiveCompute == 0 && scheduler.HighWaterCompute <= 2, "Budget leak");
Console.WriteLine("PASS released resources");
