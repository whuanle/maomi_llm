using System.Collections;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;

static partial class Suite
{
    internal static void Network(string export, string references, string evidence, bool parallel = false)
    {
        if (Directory.Exists(evidence)) throw new IOException("Use a new evidence directory; prior receipts must survive.");
        Directory.CreateDirectory(evidence);
        var indexBytes = File.ReadAllBytes(Path.Combine(references, "index.json"));
        Check.Equal("61392f8783cd0f464f0be5cadc8da3f750108b41887c2b7c63bfabae734fbec5", Digest(indexBytes), "immutable reference index");
        using var index = JsonDocument.Parse(indexBytes);
        foreach (var entry in index.RootElement.GetProperty("payloads").EnumerateObject()) VerifyFile(Path.Combine(references, entry.Name), entry.Value);
        foreach (var entry in index.RootElement.GetProperty("externalInputsAndTools").EnumerateObject()) VerifyFile(entry.Name, entry.Value);
        Check.Equal(HunyuanProfile.ManifestDigest, FileDigest(Path.Combine(export, "export-manifest.json")), "export manifest");
        using var manifest = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(export, "export-manifest.json")));
        foreach (var entry in manifest.RootElement.GetProperty("sourceFiles").EnumerateArray())
            VerifyFile(Path.Combine(Directory.GetParent(export)!.FullName, Text(entry, "file")), entry);
        Console.WriteLine("PASS all indexed source, reference and tool hashes (no missing-file skips)");
        var loader = Loader(HunyuanProfile.ModelDigest, workers: parallel ? 4 : 1);
        using var scheduler = loader.CpuScheduler;
        using var model = loader.Load(Path.Combine(export, "model.safetensors"));
        Console.WriteLine($"PASS full native model SHA; ISA={model.Kernels.Mode} FMA={model.Kernels.UsesFma}; workspace={HunyuanBuffers.Bytes}");
        Check.True(HunyuanBuffers.Bytes <= 64 * 1024 * 1024, "bounded workspace");
        using var output = new StreamWriter(Path.Combine(evidence, "outputs.jsonl")) { AutoFlush = true };
        var trace = new NumericTrace(references, evidence);
        HunyuanTranslationResult hello;
        using (var session = HunyuanTranslationSession.Create(model, new(), trace))
        {
            hello = session.Run(new("Hello, world!"));
            Check.Equal(17687, hello.GeneratedTokenIds[0], "numeric first token");
            Check.Equal(270, hello.GeneratedTokenIds[1], "numeric second token");
            Check.Equal(hello.CacheCount, session.Snapshot.CachedTokenCount, "committed actual Core KV count");
            trace.Finish(hello);
            WriteResult(output, "numeric-hello", hello);
        }
        AssertOwned(hello);
        Console.WriteLine("PASS 43 frozen numeric checkpoints, cached/full-prefix logits, full Hello generation, Core KV inputs and yields");

        using var predictions = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(references, "predictions.json")));
        Check.Throws<ArgumentOutOfRangeException>(() => model.CreateHunyuanTranslationSession(new() { RetainedKvBlocks = -1 }),
            "invalid retention rejected before session creation");
        using (var session = model.CreateHunyuanTranslationSession(new() { RetainedKvBlocks = parallel ? 2 : 0 }))
        {
            // Initial Task3 correctness sample, not the Task4 complete 60-request quality corpus.
            foreach (var row in predictions.RootElement.GetProperty("translations").EnumerateArray()
                         .Where(row => Text(row, "id").StartsWith("boundary-", StringComparison.Ordinal) || Text(row, "id") == "flores200-devtest-0001"))
            {
                var result = session.Run(Request(row)); ComparePrediction(row, result);
                WriteResult(output, Text(row, "id"), result);
                Console.WriteLine("PASS full frozen sequence " + Text(row, "id"));
            }
            var first = predictions.RootElement.GetProperty("multilingualParityOnly")[0];
            var parity = session.Run(Request(first)); ComparePrediction(first, parity);
            WriteResult(output, "multilingual-" + Text(first, "targetLanguage"), parity);
        }
        using (var session = model.CreateHunyuanTranslationSession(new() { MaxNewTokens = 1 }))
        {
            var result = session.Run(new("Hello, world!"));
            ComparePrediction(predictions.RootElement.GetProperty("forcedEosLimitOne"), result);
            WriteResult(output, "forced-limit-one", result);
        }
        NetworkLifecycle(model, output);
        NetworkSync(model);
        if (parallel && model.Kernels.UsesFma)
            Check.True(scheduler.HighWaterCompute is > 1 and <= 4, "parallel execution within the shared CPU budget");
        Check.Equal(0, scheduler.ActiveCompute, "all helpers returned");
        Check.Equal(0, scheduler.QueuedOperations, "no queued work");
        model.Dispose();
        AssertOwned(hello); Check.Equal("你好，世界！", hello.Text, "snapshot text after model disposal");
        Check.Equal(0L, loader.Budget.ReservedBytes, "network all resources reclaimed");
        Console.WriteLine("PASS result ownership after model/runtime/session disposal and zero controlled budget");
    }
    private static HunyuanTranslationRequest Request(JsonElement row) => new(Text(row, "source"), Text(row, "sourceLanguage"), Text(row, "targetLanguage"));
    private static void WriteResult(StreamWriter writer, string id, HunyuanTranslationResult result) => writer.WriteLine(new JsonObject
    {
        ["id"] = id, ["text"] = result.Text, ["tokenIds"] = new JsonArray(result.TokenIds.Select(x => (JsonNode?)JsonValue.Create(x)).ToArray()),
        ["generatedTokenIds"] = new JsonArray(result.GeneratedTokenIds.Select(x => (JsonNode?)JsonValue.Create(x)).ToArray()),
        ["sourceTokenCount"] = result.SourceTokenCount, ["inputTokenCount"] = result.InputTokenCount,
        ["generatedTokenCount"] = result.GeneratedTokenCount, ["cacheCount"] = result.CacheCount,
        ["forcedEos"] = result.ForcedEos, ["reachedTokenLimit"] = result.ReachedTokenLimit
    }.ToJsonString());
    private static void ComparePrediction(JsonElement row, HunyuanTranslationResult result)
    {
        Check.Equal(Text(row, "output"), result.Text, "frozen output");
        Check.Sequence(Ids(row, "tokenIds"), result.TokenIds, "entire causal token sequence");
        Check.Sequence(Ids(row, "generatedTokenIds"), result.GeneratedTokenIds, "generated IDs exclude whole prompt");
        Check.Equal(row.GetProperty("inputCount").GetInt32(), result.InputTokenCount, "input count");
        Check.Equal(row.GetProperty("sourceTokenCount").GetInt32(), result.SourceTokenCount, "source count");
        Check.Equal(row.GetProperty("generatedCount").GetInt32(), result.GeneratedTokenCount, "generated count");
        Check.Equal(row.GetProperty("cacheCount").GetInt32(), result.CacheCount, "actual cache count");
        Check.Equal(row.GetProperty("forcedEosProcessorApplied").GetBoolean(), result.ForcedEos, "forced EOS processor");
        Check.Equal(result.ForcedEos, result.ReachedTokenLimit, "token limit processor flag");
    }
    private static void AssertOwned(HunyuanTranslationResult result)
    {
        foreach (object ids in new object[] { result.TokenIds, result.GeneratedTokenIds })
        {
            Check.True(ids is not int[] && ids is not IList && ids is not ICollection && ids is not IList<int> && ids is not ICollection<int>, "no mutable array / SyncRoot escape");
            Check.True(ids is not ReadOnlyMemory<int>, "no public memory escape");
        }
        int[] copied = result.TokenIds.ToArray(); copied[0] = -1;
        Check.Equal(120000, result.TokenIds[0], "caller enumeration copy independent");
    }

    private static void NetworkLifecycle(LoadedModel model, StreamWriter output)
    {
        using var runtime = new RuntimeOwner(model.CreateInferenceRuntime(new() { MaxSessions = 2 }));
        using var entered = new ManualResetEventSlim(); using var release = new ManualResetEventSlim();
        var trace = new CallbackTrace((point, _) => { if (point == HunyuanCheckpoint.BeforePrefill) { entered.Set(); Check.True(release.Wait(TimeSpan.FromSeconds(30)), "release test gate"); } });
        var program = new HunyuanTranslationProgram(model, new() { MaxNewTokens = 1 }, trace);
        var session = new HunyuanTranslationInferenceSession(runtime.Value, model, program, null);
        try
        {
            var before = session.Snapshot;
            using var stop = new CancellationTokenSource();
            var task = session.Submit(new("Hello, world!"), new() { ExpectedRevision = before.Revision }, stop.Token);
            Check.True(entered.Wait(TimeSpan.FromSeconds(30)), "operation entered");
            var active = session.Snapshot;
            Check.True(active.Busy && active.SequenceId != before.SequenceId, "reset before admitted writer");
            Check.ThrowsEngine(EngineError.SessionBusy, () => session.Submit(new("other")), "busy rejects before reset");
            Check.Equal(active.SequenceId, session.Snapshot.SequenceId, "busy sequence untouched");
            Check.Equal(active.Revision, session.Snapshot.Revision, "busy revision untouched");
            stop.Cancel(); release.Set();
            Check.Equal(InferenceTaskStatus.Cancelled, task.Completion.GetAwaiter().GetResult().Status, "cancelled status");
            Check.Equal(0, session.Snapshot.CachedTokenCount, "rollback to empty sequence");
            var idle = session.Snapshot;
            Check.ThrowsEngine(EngineError.StaleSessionRevision, () => session.Submit(new("Hello"), new() { ExpectedRevision = idle.Revision - 1 }), "stale expected revision");
            Check.Equal(idle, session.Snapshot, "stale rejection never resets");
            var retry = session.Submit(new("Hello, world!"), new() { ExpectedRevision = idle.Revision });
            var result = Completed(retry); Check.True(retry.TaskId != task.TaskId, "new Core task ID on retry");
            Check.Equal(28, result.CacheCount, "retry computed prefill");
            var sequence = session.Snapshot.SequenceId;
            var repeat = Completed(session.Submit(new("Hello, world!")));
            Check.True(sequence != session.Snapshot.SequenceId, "same request independent reset");
            Check.Sequence(result.TokenIds, repeat.TokenIds, "same request repeat");
            var different = Completed(session.Submit(new("The server is ready.")));
            Check.True(different.TokenIds.Count != result.TokenIds.Count || !different.TokenIds.SequenceEqual(result.TokenIds), "different independent prompt");
            WriteResult(output, "retry", result); WriteResult(output, "reuse-same", repeat); WriteResult(output, "reuse-different", different);
        }
        finally { release.Set(); session.DisposeAsync().AsTask().GetAwaiter().GetResult(); }

        // Cancel/fault after a complete all-layer forward; Core must erase the uncommitted KV tail.
        foreach (bool fault in new[] { false, true })
        {
            using var stop = new CancellationTokenSource(); bool inject = true;
            var after = new CallbackTrace((point, _) =>
            {
                if (inject && point == HunyuanCheckpoint.AfterForward)
                { inject = false; if (fault) throw new ArithmeticException("injected post-forward fault"); stop.Cancel(); }
            });
            var tested = new HunyuanTranslationInferenceSession(runtime.Value, model,
                new(model, new() { MaxNewTokens = 1 }, after), null);
            try
            {
                var failed = tested.Submit(new("Hello, world!"), cancellationToken: stop.Token).Completion.GetAwaiter().GetResult();
                Check.Equal(fault ? InferenceTaskStatus.Failed : InferenceTaskStatus.Cancelled, failed.Status, "post-forward rollback terminal");
                Check.True(failed.Output is null, "no partial publication");
                Check.Equal(0, tested.Snapshot.CachedTokenCount, "complete layer tail rolled back");
                Check.Equal(28, Completed(tested.Submit(new("Hello, world!"))).CacheCount, "post-rollback retry");
            }
            finally { tested.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        }
        Console.WriteLine("PASS Busy/stale gates, cancellation before/after KV, fault rollback, retry, independent same/different requests and Core task IDs");
    }
    private static HunyuanTranslationResult Completed(InferenceTask<HunyuanTranslationResult> task)
    {
        var result = task.Completion.GetAwaiter().GetResult();
        Check.Equal(InferenceTaskStatus.Completed, result.Status, result.Error?.Message ?? "Core completion");
        return result.Output!;
    }

    private static void NetworkSync(LoadedModel model)
    {
        for (int scheduling = 0; scheduling < 3; scheduling++)
        {
            Action exercise = () =>
            {
                var previous = SynchronizationContext.Current; var context = new RejectPostContext();
                SynchronizationContext.SetSynchronizationContext(context);
                try
                {
                    using var session = model.CreateHunyuanTranslationSession(new() { MaxNewTokens = 1 });
                    Check.Equal(1, session.Run(new("Hello, world!")).GeneratedTokenCount, "sync run");
                    session.Dispose();
                    Check.True(ReferenceEquals(context, SynchronizationContext.Current), "synchronization context restored");
                }
                finally { SynchronizationContext.SetSynchronizationContext(previous); }
            };
            if (scheduling == 0) exercise();
            else if (scheduling == 1) Task.Run(exercise).WaitAsync(TimeSpan.FromMinutes(2)).GetAwaiter().GetResult();
            else Task.Factory.StartNew(exercise, CancellationToken.None, TaskCreationOptions.None, new InlinePoolScheduler())
                    .WaitAsync(TimeSpan.FromMinutes(2)).GetAwaiter().GetResult();
        }
        HunyuanTranslationSession? owner = null; int checks = 0;
        var trace = new CallbackTrace((point, _) =>
        {
            if (point is not (HunyuanCheckpoint.BeforePrefill or HunyuanCheckpoint.Disposed)) return;
            Check.Throws<InvalidOperationException>(() => owner!.DisposeAsync(), "Core own-operation async shutdown guard preserved"); checks++;
            Check.Throws<InvalidOperationException>(() => Task.Factory.StartNew(() => owner!.DisposeAsync(), CancellationToken.None,
                TaskCreationOptions.None, new InlinePoolScheduler()).GetAwaiter().GetResult(), "custom scheduler preserves own-operation ExecutionContext"); checks++;
            if (point == HunyuanCheckpoint.BeforePrefill)
            {
                Check.Throws<InvalidOperationException>(() => owner!.Run(new("nested")), "CPU permit nested sync wait refused");
                Check.Throws<InvalidOperationException>(() => owner!.Dispose(), "CPU permit sync dispose refused"); checks += 2;
            }
        });
        owner = HunyuanTranslationSession.Create(model, new() { MaxNewTokens = 1 }, trace);
        using (owner) owner.Run(new("Hello, world!"));
        Check.Equal(6, checks, "both operation execute/dispose guards and custom scheduler context flow");
        Console.WriteLine("PASS UI/pool SyncContext Run/Dispose, context restoration, CPU sync wait and Core own-operation shutdown guards");
    }
    private sealed class RejectPostContext : SynchronizationContext
    { public override void Post(SendOrPostCallback d, object? state) => throw new InvalidOperationException("Synchronous bridge captured UI context."); }
    private sealed class InlinePoolScheduler : TaskScheduler
    {
        protected override IEnumerable<Task> GetScheduledTasks() => [];
        protected override void QueueTask(Task task) => ThreadPool.QueueUserWorkItem(_ => TryExecuteTask(task));
        protected override bool TryExecuteTaskInline(Task task, bool taskWasPreviouslyQueued) => TryExecuteTask(task);
    }
    private sealed class CallbackTrace(Action<HunyuanCheckpoint, int> callback) : IHunyuanTrace
    { public void Checkpoint(HunyuanCheckpoint checkpoint, int index) => callback(checkpoint, index); }
    private sealed class RuntimeOwner(InferenceRuntime runtime) : IDisposable
    { internal InferenceRuntime Value => runtime; public void Dispose() => runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
}

sealed class NumericTrace : IHunyuanTrace
{
    private readonly string _references, _evidence;
    private readonly JsonDocument _numeric;
    private readonly HashSet<string> _seen = new(StringComparer.Ordinal);
    private readonly JsonArray _deltas = [];
    private readonly List<(InferenceTaskId Task, string Stage, int Cache)> _steps = [];
    private float[]? _cached;
    private int[]? _prompt, _cachedInputs;
    internal NumericTrace(string references, string evidence)
    { _references = references; _evidence = evidence; _numeric = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(references, "numeric.json"))); }
    public bool CaptureValues => true;
    public void Tokens(ReadOnlySpan<int> ids) => _prompt = ids.ToArray();
    public void CachedInputs(ReadOnlySpan<int> ids) => _cachedInputs = ids.ToArray();
    public void Step(InferenceTaskId taskId, string stage, int cacheCount) => _steps.Add((taskId, stage, cacheCount));
    public void Values(string name, ReadOnlySpan<float> values)
    {
        if (name == "decode1.cached_for_parity") { _cached = values.ToArray(); return; }
        if (!_numeric.RootElement.GetProperty("checkpoints").TryGetProperty(name, out var spec)) throw new InvalidOperationException("Unexpected checkpoint " + name);
        Check.True(_seen.Add(name), "checkpoint once " + name);
        File.WriteAllBytes(Path.Combine(_evidence, name + ".actual.f32"), MemoryMarshal.AsBytes(values).ToArray());
        byte[] expectedBytes = File.ReadAllBytes(Path.Combine(_references, "numeric", SuiteText(spec, "file")));
        var expected = MemoryMarshal.Cast<byte, float>(expectedBytes);
        Check.Equal(expected.Length, values.Length, "checkpoint shape " + name);
        double max = 0; int worst = -1;
        for (int i = 0; i < values.Length; i++)
        { Check.True(float.IsFinite(values[i]), "finite " + name); double delta = Math.Abs((double)expected[i] - values[i]); if (delta > max) { max = delta; worst = i; } }
        _deltas.Add((JsonNode)new JsonObject { ["name"] = name, ["maximumAbsoluteError"] = max, ["worstIndex"] = worst });
        File.WriteAllText(Path.Combine(_evidence, "numeric-deltas.json"), _deltas.ToJsonString(new JsonSerializerOptions { WriteIndented = true }));
        Console.WriteLine($"NUMERIC {name} maxAbs={max:R} at={worst}");
        Check.True(max <= .003, "frozen .003 numeric gate " + name);
        if (name == "decode1.full_prefix_last_logits")
        {
            double parity = 0;
            for (int i = 0; i < values.Length; i++) parity = Math.Max(parity, Math.Abs((double)values[i] - _cached![i]));
            File.WriteAllText(Path.Combine(_evidence, "cached-full-prefix.json"), new JsonObject { ["nativeMaxAbsoluteError"] = parity, ["sourceMaxAbsoluteError"] = 0.000017642974853515625, ["gate"] = .003 }.ToJsonString());
            Check.True(parity <= .003, "native cached/full-prefix .003 gate");
        }
    }
    internal void Finish(HunyuanTranslationResult result)
    {
        Check.Equal(43, _seen.Count, "all 43 frozen numeric checkpoints");
        Check.Sequence(_numeric.RootElement.GetProperty("promptIds").EnumerateArray().Select(x => x.GetInt32()), _prompt!, "frozen numeric prompt");
        Check.Sequence(result.TokenIds.Take(result.TokenIds.Count - 1), _cachedInputs!, "actual Core cached inputs exclude last sample");
        Check.Equal(result.GeneratedTokenCount, _steps.Count, "one yield after every complete input (prefill + decoder inputs)");
        Check.Equal("Prefill", _steps[0].Stage, "first stage prefill");
        for (int i = 0; i < _steps.Count; i++)
        { Check.Equal(_steps[0].Task, _steps[i].Task, "one Core task"); Check.Equal(result.InputTokenCount + i, _steps[i].Cache, "actual all-layer valid count per forward"); }
        File.WriteAllText(Path.Combine(_evidence, "stages.json"), new JsonArray(_steps.Select(x => (JsonNode?)new JsonObject { ["taskId"] = x.Task.Value.ToString(), ["stage"] = x.Stage, ["cacheCount"] = x.Cache }).ToArray()).ToJsonString());
        _numeric.Dispose();
    }
    private static string SuiteText(JsonElement value, string key) => value.GetProperty(key).GetString()!;
}
