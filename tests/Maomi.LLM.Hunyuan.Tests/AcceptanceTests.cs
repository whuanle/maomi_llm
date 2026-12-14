using System.Collections;
using System.Reflection;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Diagnostics.CodeAnalysis;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.State;

static partial class Suite
{
    internal static void Acceptance(string mode, string export, string references, string evidence)
    {
        if (Directory.Exists(evidence)) throw new IOException("Fresh acceptance output required.");
        Directory.CreateDirectory(evidence);
        Check.Equal("61392f8783cd0f464f0be5cadc8da3f750108b41887c2b7c63bfabae734fbec5", FileDigest(Path.Combine(references, "index.json")), "frozen reference index");
        using var index = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(references, "index.json")));
        foreach (var entry in index.RootElement.GetProperty("payloads").EnumerateObject()) VerifyFile(Path.Combine(references, entry.Name), entry.Value);
        foreach (var entry in index.RootElement.GetProperty("externalInputsAndTools").EnumerateObject()) VerifyFile(entry.Name, entry.Value);
        using var output = new StreamWriter(Path.Combine(evidence, "outputs.jsonl")) { AutoFlush = true };
        var loader = Loader(HunyuanProfile.ModelDigest);
        using (var model = loader.Load(Path.Combine(export, "model.safetensors")))
        {
            Console.WriteLine($"IDENTITY model={HunyuanProfile.ModelDigest} kernels={model.Kernels.Mode} fma={model.Kernels.UsesFma} dynamicCode={System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported}");
            if (mode is "acceptance-corpus" or "acceptance-numeric")
            {
                var trace = new NumericTrace(references, evidence);
                using var session = HunyuanTranslationSession.Create(model, new(), trace);
                var result = session.Run(new("Hello, world!")); trace.Finish(result); WriteResult(output, "numeric-hello", result);
                Check.Equal(17687, result.GeneratedTokenIds[0], "first sampled ID"); Check.Equal(270, result.GeneratedTokenIds[1], "second sampled ID");
            }
            if (mode == "acceptance-corpus")
            {
                using var predictions = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(references, "predictions.json")));
                using var session = model.CreateHunyuanTranslationSession(); int count = 0;
                foreach (string group in new[] { "translations", "multilingualParityOnly" })
                    foreach (var row in predictions.RootElement.GetProperty(group).EnumerateArray())
                    {
                        var result = session.Run(Request(row)); ComparePrediction(row, result); AssertOwned(result);
                        WriteResult(output, group == "translations" ? Text(row, "id") : "parity-" + Text(row, "targetLanguage"), result);
                        Console.WriteLine($"PASS frozen full sequence {++count}/60 {group} {row.GetProperty("targetLanguage").GetString()}");
                    }
                Check.Equal(60, count, "all complete original requests");
            }
            else if (mode == "acceptance-life") AcceptanceLife(model, references, evidence, output);
            else if (mode == "acceptance-concurrent") AcceptanceConcurrent(model, references, evidence, output);
            else if (mode == "acceptance-bounds") AcceptanceBounds(model, references, output);
            else if (mode != "acceptance-numeric") throw new ArgumentException("Unknown acceptance mode: " + mode);
        }
        Zero(loader.Budget, "model disposed"); loader.Budget.CpuScheduler.Dispose();
        Console.WriteLine("PASS acceptance phase; final controlled model/session/cache/scratch/task/input/event/CPU ledgers zero");
    }

    private static void Zero(Maomi.LLM.Runtime.Memory.MemoryBudget budget, string phase)
    {
        Check.Equal(0L, budget.ReservedBytes, phase + " reserved"); Check.Equal(0, budget.ActiveSessions, phase + " leases");
        Check.Equal(0, budget.CpuScheduler.ActiveCompute, phase + " active CPU"); Check.Equal(0, budget.CpuScheduler.QueuedOperations, phase + " waiting CPU");
    }
    private static void Drained(InferenceRuntime runtime)
    {
        Check.Equal(0, runtime.ActiveTaskCount, "no active tasks"); Check.Equal(0L, runtime.RetainedInputBytes, "no retained inputs");
    }

    private static void AcceptanceBounds(LoadedModel model, string references, StreamWriter output)
    {
        using var b = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(references, "tokenizer-boundaries.json")));
        var max = b.RootElement.GetProperty("maxPrompt");
        using var session = model.CreateHunyuanTranslationSession(new() { MaxNewTokens = 1 });
        var result = session.Run(Request(max)); Check.Equal(512, result.InputTokenCount, "real 512-ID forward");
        Check.Equal(512, result.CacheCount, "512 all-layer valid KV inputs"); Check.True(result.ForcedEos, "max1 force"); WriteResult(output, "real-prompt512-max1", result);
        Check.ThrowsEngine(EngineError.InputLimitExceeded, () => session.Run(Request(max) with { Source = Text(max, "source") + " x" }), "513 prompt rejected");
        var raw = b.RootElement.GetProperty("maxRawBytes");
        string text = string.Concat(Enumerable.Repeat(Text(raw, "repeat"), raw.GetProperty("count").GetInt32()));
        Check.Equal(65536, System.Text.Encoding.UTF8.GetByteCount(text), "actual raw bytes");
        result = session.Run(new(text)); Check.Equal(Ids(raw, "promptIds").Length, result.InputTokenCount, "raw cap actual forward"); WriteResult(output, "real-raw65536", result);
        Check.ThrowsEngine(EngineError.InputLimitExceeded, () => session.Run(new(text + "\r")), "raw65537 rejected");
        foreach (string invalid in new[] { "\ud800", "\udfff", "a\ud800z", "\udfff\ud800" }) Check.Throws<ArgumentException>(() => session.Run(new(invalid)), "invalid Unicode rejected");
        Check.Equal(0, session.Snapshot.CachedTokenCount, "invalid rollback");
        result = session.Run(new("Hello, world!")); Check.Equal(28, result.InputTokenCount, "long-short independent prompt"); WriteResult(output, "long-short", result);
        Console.WriteLine("PASS actual real-model 512-ID, raw65536 forward; 513/raw65537/illegal Unicode reject; 262144 normalized bound unreachable under identity+raw65536");
    }

    private static readonly BindingFlags Hidden = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
    [UnconditionalSuppressMessage("Trimming", "IL2075", Justification = "JIT-only acceptance reflection observes Core allocations; public AOT consumer uses no reflection.")]
    private static object Field(object owner, string name) => owner.GetType().GetField(name, Hidden)!.GetValue(owner)!;
    private static KvCache Cache(HunyuanTranslationInferenceSession session) => (KvCache)Field(Field(session, "_session"), "Cache");
    private static byte[][][] Arrays(KvCache cache)
    {
        var result = new List<byte[][]>();
        for (object? block = Field(cache, "_first"); block is not null; block = Field(block, "Next"))
            result.AddRange(new[] { (byte[][])Field(block, "Keys"), (byte[][])Field(block, "Values") });
        return result.ToArray();
    }
    private static void EmptyCache(HunyuanTranslationInferenceSession session)
    {
        var cache = Cache(session); Check.Equal(0, cache.CommittedTokenCount, "empty committed KV");
        Check.True(cache.GetType().GetField("_first", Hidden)!.GetValue(cache) is null, "no retained KV blocks after rollback/reset");
        Check.True(cache.GetType().GetField("_writer", Hidden)!.GetValue(cache) is null, "no outstanding transaction");
    }
    private static void AcceptanceLife(LoadedModel model, string references, string evidence, StreamWriter output)
    {
        // Separate modes avoid repeating the already-qualified basic Busy/stale/sync suite.
        LifecycleCancellation(model, output);
        LifecycleQueue(model, evidence);
        LifecycleStreams(model, output);
        LifecycleClose(model, output);
        Console.WriteLine("PASS extended rollback/timeout/queue/fairness/slow-stream/race/close campaign");
    }

    private static void LifecycleCancellation(LoadedModel model, StreamWriter output)
    {
        using var runtime = new RuntimeOwner(model.CreateInferenceRuntime(new() { MaxSessions = 1 }));
        foreach (string stage in new[] { "prefill-layer", "decoder-layer", "decoder-token", "before-publish", "fault" })
        {
            using var stop = new CancellationTokenSource(); bool inject = true; int forwards = 0; int visited = 0;
            HunyuanTranslationInferenceSession? session = null;
            var trace = new CallbackTrace((point, index) =>
            {
                if (point == HunyuanCheckpoint.AfterForward) forwards++;
                if (point == HunyuanCheckpoint.Layer) visited++;
                bool hit = stage switch
                {
                    "prefill-layer" => point == HunyuanCheckpoint.Layer && index == 16 && forwards == 0,
                    "decoder-layer" => point == HunyuanCheckpoint.Layer && index == 16 && forwards == 1,
                    "decoder-token" => point == HunyuanCheckpoint.AfterForward && forwards == 2,
                    "before-publish" or "fault" => point == HunyuanCheckpoint.BeforePublish,
                    _ => false
                };
                if (!inject || !hit) return; inject = false;
                var cache = Cache(session!); var arrays = Arrays(cache);
                Check.True(arrays.Length > 0 && arrays.All(a => a.Length == 32), "all 32 K/V layer arrays allocated");
                if (stage is "decoder-token" or "before-publish" or "fault")
                {
                    // Every actual K/V layer is written; no final sampled EOS is forwarded.
                    Check.True(arrays.All(a => a.All(x => x.Any(b => b != 0))), "every real layer K/V contains computed data");
                }
                if (stage == "fault") throw new ArithmeticException("acceptance injected publication fault");
                stop.Cancel();
            });
            session = new(runtime.Value, model, new(model, new() { MaxNewTokens = 3 }, trace), null);
            try
            {
                var failed = session.Submit(new("Hello, world!"), cancellationToken: stop.Token).Completion.GetAwaiter().GetResult();
                Check.True(!inject && visited > 0, "reached actual " + stage);
                Check.Equal(stage == "fault" ? InferenceTaskStatus.Failed : InferenceTaskStatus.Cancelled, failed.Status, stage);
                Check.True(failed.Output is null, "failed task publishes no output"); EmptyCache(session); Drained(runtime.Value);
                var retry = Completed(session.Submit(new("Hello, world!"))); Check.Sequence(new[] { 17687, 270, 120020 }, retry.GeneratedTokenIds, "retry exact IDs");
                WriteResult(output, "retry-" + stage, retry);
            }
            finally { session.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        }
        // Manual clock: deadline checked by Core after a genuine neural fragment, no caller cancellation.
        var clock = new AcceptanceClock();
        using var timedRuntime = new RuntimeOwner(model.CreateInferenceRuntime(new(), clock));
        var timedTrace = new CallbackTrace((point, _) => { if (point == HunyuanCheckpoint.AfterForward) clock.Advance(TimeSpan.FromMinutes(2)); });
        var timed = new HunyuanTranslationInferenceSession(timedRuntime.Value, model, new(model, new() { MaxNewTokens = 1 }, timedTrace), null);
        try
        {
            var failed = timed.Submit(new("Hello, world!"), new() { Timeout = TimeSpan.FromMinutes(1) }).Completion.GetAwaiter().GetResult();
            Check.Equal(InferenceTaskStatus.TimedOut, failed.Status, "actual Core deadline"); Check.Equal(InferenceFailureReason.Timeout, failed.Error!.Reason, "separate timeout reason");
            Check.True(failed.Output is null, "timeout no output"); EmptyCache(timed); Drained(timedRuntime.Value);
            WriteResult(output, "retry-timeout", Completed(timed.Submit(new("Hello, world!"))));
        }
        finally { timed.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        Console.WriteLine("PASS partial layer/prefill/decoder/full-token/prepublish cancel, fault and deterministic timeout; full KV rollback and exact retry");
    }

    private sealed class AcceptanceClock : TimeProvider
    {
        private long _ticks;
        public override DateTimeOffset GetUtcNow() => DateTimeOffset.UnixEpoch.AddTicks(Interlocked.Read(ref _ticks));
        internal void Advance(TimeSpan amount) => Interlocked.Add(ref _ticks, amount.Ticks);
        // The runtime's deadline checks use GetUtcNow at execution and commit. Timer callbacks
        // stay dormant so the test deterministically exercises that exact path.
        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period) => new DormantTimer();
        private sealed class DormantTimer : ITimer { public bool Change(TimeSpan a, TimeSpan b) => true; public void Dispose() { } public ValueTask DisposeAsync() => ValueTask.CompletedTask; }
    }

    private static void LifecycleQueue(LoadedModel model, string evidence)
    {
        using var runtime = new RuntimeOwner(model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 2, MaxSessions = 3 }));
        using var entered = new ManualResetEventSlim(); using var release = new ManualResetEventSlim();
        var steps = new List<InferenceTaskId>();
        var block = new QueueTrace(steps, entered, release);
        var first = new HunyuanTranslationInferenceSession(runtime.Value, model, new(model, new() { MaxNewTokens = 3 }, block), null);
        var second = new HunyuanTranslationInferenceSession(runtime.Value, model, new(model, new() { MaxNewTokens = 3 }, new QueueTrace(steps)), null);
        var third = runtime.Value.CreateHunyuanTranslationSession(model, new() { MaxNewTokens = 1 });
        try
        {
            var a = first.Submit(new("Hello, world!")); Check.True(entered.Wait(TimeSpan.FromSeconds(60)), "blocked first worker");
            var b = second.Submit(new("Hello, world!")); var c = third.Submit(new("The server is ready."));
            Check.Equal(InferenceTaskStatus.Queued, b.Snapshot.Status, "second queued");
            var scratch = (Array)Field(runtime.Value, "_scratch");
            int[] lengths = scratch.Cast<object>().Select(x => ((byte[])Field(x, "_bytes")).Length).ToArray();
            Check.Equal(1, lengths.Count(x => x == HunyuanBuffers.Bytes), "only running task allocates actual large scratch");
            Check.Equal(2, lengths.Count(x => x == 0), "fresh queued arenas are cold, no workspace arrays");
            File.WriteAllText(Path.Combine(evidence, "queued-arrays.json"), new JsonObject { ["lengths"] = new JsonArray(lengths.Select(x => (JsonNode?)JsonValue.Create(x)).ToArray()), ["workspace"] = HunyuanBuffers.Bytes, ["note"] = "Reservation/metadata exists; only actual arena byte[] lengths observed. No claim of zero process allocation." }.ToJsonString());
            Check.True(c.Cancel(), "queued cancellation wins"); Check.Equal(InferenceTaskStatus.Cancelled, c.Completion.GetAwaiter().GetResult().Status, "queued terminal"); EmptyCache(third);
            release.Set(); var ar = Completed(a); var br = Completed(b); Check.Sequence(ar.TokenIds, br.TokenIds, "concurrent exact output isolation");
            Check.True(a.TaskId != b.TaskId && a.Snapshot.SessionId != b.Snapshot.SessionId && a.Snapshot.SequenceId != b.Snapshot.SequenceId, "concurrent distinct identities");
            Check.Sequence(new[] { a.TaskId, b.TaskId, a.TaskId, b.TaskId, a.TaskId, b.TaskId }, steps, "one-worker round robin at actual token boundaries");
            File.WriteAllText(Path.Combine(evidence, "fairness.json"), new JsonArray(steps.Select(x => (JsonNode?)JsonValue.Create(x.Value.ToString())).ToArray()).ToJsonString());
            Drained(runtime.Value);
        }
        finally { release.Set(); first.DisposeAsync().AsTask().GetAwaiter().GetResult(); second.DisposeAsync().AsTask().GetAwaiter().GetResult(); third.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        Console.WriteLine("PASS cold queued arena allocation observation, queued cancel, one-worker fairness and concurrent identities");
    }
    private sealed class QueueTrace(List<InferenceTaskId> steps, ManualResetEventSlim? entered = null, ManualResetEventSlim? release = null) : IHunyuanTrace
    {
        public void Checkpoint(HunyuanCheckpoint checkpoint, int index)
        {
            if (checkpoint == HunyuanCheckpoint.BeforePrefill && entered is not null) { entered.Set(); Check.True(release!.Wait(TimeSpan.FromMinutes(2)), "queue gate"); }
        }
        public void Step(InferenceTaskId taskId, string stage, int cacheCount) { lock (steps) steps.Add(taskId); }
    }

    private static void LifecycleStreams(LoadedModel model, StreamWriter output)
    {
        using var runtime = new RuntimeOwner(model.CreateInferenceRuntime(new() { StreamBufferCapacity = 1 }));
        var slow = runtime.Value.CreateHunyuanTranslationSession(model, new() { MaxNewTokens = 3 });
        try
        {
            var task = slow.Submit(new("Hello, world!"), new() { Streaming = true });
            var failed = task.Completion.GetAwaiter().GetResult();
            Check.Equal(InferenceTaskStatus.Failed, failed.Status, "bounded slow stream"); Check.Equal(InferenceFailureReason.SlowConsumer, failed.Error!.Reason, "slow consumer reason");
            EmptyCache(slow); Check.True(failed.Output is null, "slow stream no output");
            var events = new List<InferenceEvent>();
            Task.Run(async () => { await foreach (var item in task.Events) events.Add(item); }).GetAwaiter().GetResult();
            Check.Equal(2, events.Count, "one data plus terminal bounded buffer"); Check.True(!events[0].IsTerminal && events[1].IsTerminal, "slow event terminal shape");
            WriteResult(output, "retry-slow-consumer", Completed(slow.Submit(new("Hello, world!"))));
        }
        finally { slow.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        foreach (bool cancelWins in new[] { true, false })
        {
            using var atDispose = new ManualResetEventSlim(); using var release = new ManualResetEventSlim();
            var trace = new CallbackTrace((point, _) => { if (point == HunyuanCheckpoint.Disposed) { atDispose.Set(); Check.True(release.Wait(TimeSpan.FromMinutes(2)), "commit race gate"); } });
            var session = new HunyuanTranslationInferenceSession(runtime.Value, model, new(model, new() { MaxNewTokens = 1 }, trace), null);
            try
            {
                var task = session.Submit(new("Hello, world!")); Check.True(atDispose.Wait(TimeSpan.FromMinutes(2)), "operation disposal before commit decision");
                if (cancelWins) Check.True(task.Cancel(), "predecision cancellation wins");
                release.Set(); var done = task.Completion.GetAwaiter().GetResult();
                Check.Equal(cancelWins ? InferenceTaskStatus.Cancelled : InferenceTaskStatus.Completed, done.Status, "single race winner");
                if (cancelWins) { Check.True(done.Output is null, "cancel winner no output"); EmptyCache(session); }
                else { Check.Equal(28, session.Snapshot.CachedTokenCount, "commit winner KV"); WriteResult(output, "commit-winner", done.Output!); }
                Check.True(!task.Cancel(), "postdecision cancellation loses"); Drained(runtime.Value);
            }
            finally { release.Set(); session.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
        }
        Console.WriteLine("PASS bounded slow stream rollback/drain/retry and deterministic cancellation-versus-commit winners");
    }

    private static void LifecycleClose(LoadedModel model, StreamWriter output)
    {
        foreach (bool closeRuntime in new[] { false, true })
        {
            var runtime = model.CreateInferenceRuntime(new()); using var entered = new ManualResetEventSlim(); using var release = new ManualResetEventSlim();
            var trace = new CallbackTrace((point, _) => { if (point == HunyuanCheckpoint.AfterForward) { entered.Set(); Check.True(release.Wait(TimeSpan.FromMinutes(2)), "close gate"); } });
            var session = new HunyuanTranslationInferenceSession(runtime, model, new(model, new() { MaxNewTokens = 1 }, trace), null);
            try
            {
                var task = session.Submit(new("Hello, world!")); Check.True(entered.Wait(TimeSpan.FromMinutes(2)), "close after neural KV");
                var drain = closeRuntime ? runtime.DisposeAsync().AsTask() : session.DisposeAsync().AsTask();
                Check.True(!drain.IsCompleted, "close waits for active step"); release.Set(); drain.GetAwaiter().GetResult();
                var done = task.Completion.GetAwaiter().GetResult(); Check.Equal(InferenceTaskStatus.Cancelled, done.Status, "close cancels active task"); Check.True(done.Output is null, "close no publication");
                Check.Equal(0, runtime.SessionCount, "close releases session"); Drained(runtime);
            }
            finally { release.Set(); runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
            Check.Equal(0, runtime.TerminalRecordCount, "runtime disposal releases terminal metadata");
        }
        // Keep an existing lease while owner admission closes; public result owns its snapshot.
        var ownerRuntime = model.CreateInferenceRuntime(new()); var existing = ownerRuntime.CreateHunyuanTranslationSession(model, new() { MaxNewTokens = 1 });
        model.Dispose(); Check.ThrowsEngine(EngineError.ModelClosing, () => ownerRuntime.CreateHunyuanTranslationSession(model), "new lease after owner close");
        var retained = Completed(existing.Submit(new("Hello, world!"))); WriteResult(output, "owner-close-existing-lease", retained);
        existing.DisposeAsync().AsTask().GetAwaiter().GetResult(); ownerRuntime.DisposeAsync().AsTask().GetAwaiter().GetResult(); AssertOwned(retained);
        Check.Equal(28, retained.InputTokenCount, "owned output after all close");
        Check.Equal(0, ownerRuntime.SessionCount, "owner final session zero"); Drained(ownerRuntime);
        Console.WriteLine("PASS session/runtime close after actual KV, drain, owner lease preservation/refusal and result ownership");
    }

    internal static void AcceptanceCapacity(string export, string references, string evidence, string oracle, string expectedDigest)
    {
        if (Directory.Exists(evidence)) throw new IOException("Fresh capacity output required.");
        Directory.CreateDirectory(evidence);
        Check.Equal("a0e7c86aba85ad8d988b0108c1b334d8369fcb6c6340839b69e4ef89d22a42d7", expectedDigest, "independent pre-native oracle pin");
        Check.Equal(expectedDigest, FileDigest(oracle), "actual frozen source capacity file");
        using var prediction = JsonDocument.Parse(File.ReadAllBytes(oracle)); var row = prediction.RootElement;
        Check.Equal("qualified-real-source", Text(row,"modelKind"), "real model, no zero-neural fixture");
        Check.Equal(512, row.GetProperty("inputCount").GetInt32(), "independent maximal input");
        Check.Equal(160, row.GetProperty("generatedCount").GetInt32(), "independent maximal generation");
        Check.Equal(671, row.GetProperty("cacheCount").GetInt32(), "independent joint actual KV bound");
        int[] wanted = Ids(row,"tokenIds");
        var loader = Loader(HunyuanProfile.ModelDigest);
        HunyuanTranslationResult retained;
        using (var model = loader.Load(Path.Combine(export,"model.safetensors")))
        {
            using var runtime = new RuntimeOwner(model.CreateInferenceRuntime(new()));
            HunyuanTranslationInferenceSession? session=null; bool capacity=true; int forwards=0;
            var coverage = new JsonArray();
            var trace = new CallbackTrace((point,index)=>
            {
                if(point==HunyuanCheckpoint.BeforePrefill)
                {
                    var cache=Cache(session!); var writer=(KvCacheTransaction)Field(cache,"_writer");
                    Check.Equal(0,cache.CommittedTokenCount,"independent prefill committed count");
                    Check.Equal(0,writer.BaseTokenCount,"new transaction base"); Check.Equal(0,writer.ValidTokenCount,"new transaction valid length");
                    Check.True(cache.GetType().GetField("_first",Hidden)!.GetValue(cache) is null,"reset released all old KV blocks before new prefill");
                }
                if(point!=HunyuanCheckpoint.AfterForward || !capacity) return;
                int count=512+index-1; var transaction=(KvCacheTransaction)Field(Cache(session!),"_writer");
                Check.Equal(count,transaction.ValidTokenCount,"actual all-layer KV valid boundary");
                int[] keys=(int[])Field(transaction,"_keysEnd"),values=(int[])Field(transaction,"_valuesEnd");
                Check.Equal(32,keys.Length,"all key layers");Check.Equal(32,values.Length,"all value layers");
                Check.True(keys.All(x=>x==count) && values.All(x=>x==count),"all32 K+V contiguous coverage before valid advance");
                Check.Equal(count,(int)Field(transaction,"_idsEnd"),"actual IDs written to valid boundary");
                int[] ids=new int[count];transaction.ReadTokenIds(0,ids);Check.Sequence(wanted.Take(count),ids,"every actual forwarded token prefix");
                coverage.Add((JsonNode)new JsonObject{["generatedStep"]=index,["validCount"]=count,["keyEndMin"]=keys.Min(),["keyEndMax"]=keys.Max(),["valueEndMin"]=values.Min(),["valueEndMax"]=values.Max(),["idsEnd"]=(int)Field(transaction,"_idsEnd")});
                forwards++;
                if(index==1 || index%20==0) Console.WriteLine($"CAPACITY actual neural generated={index}/160 valid={count}/671");
            });
            session=new(runtime.Value,model,new(model,new(){MaxNewTokens=160},trace),null);
            try
            {
                retained=Completed(session.Submit(Request(row)));ComparePrediction(row,retained);
                Check.Equal(160,forwards,"actual160 complete neural forwards/yields");
                Check.Equal(671,session.Snapshot.CachedTokenCount,"actual joint maximum committed cache");
                int[] forwarded=new int[671];Cache(session).ReadTokenIds(0,forwarded);Check.Sequence(wanted.Take(671),forwarded,"finalEOS not forwarded");
                File.WriteAllText(Path.Combine(evidence,"all-layer-coverage.json"),coverage.ToJsonString());
                using var output=new StreamWriter(Path.Combine(evidence,"outputs.jsonl")){AutoFlush=true};WriteResult(output,"real-512-160-671",retained);
                capacity=false;var shortResult=Completed(session.Submit(new("Hello, world!")));
                Check.Sequence(new[]{17687,270,3042,2853,120020},shortResult.GeneratedTokenIds,"long-short no tail/history contamination");
                Check.Equal(32,session.Snapshot.CachedTokenCount,"long-short cache shrinks");WriteResult(output,"joint-bound-then-short",shortResult);Drained(runtime.Value);
            }
            finally{session.DisposeAsync().AsTask().GetAwaiter().GetResult();}
            runtime.Dispose();Check.Equal(0,runtime.Value.SessionCount,"disposed session ledger");Check.Equal(0,runtime.Value.TerminalRecordCount,"disposed terminal ledger");
            Check.True(((Array)Field(runtime.Value,"_scratch")).Cast<object>().All(x=>((byte[])Field(x,"_bytes")).Length==0),"all owned scratch arrays released at runtime disposal");
        }
        AssertOwned(retained);Check.Sequence(wanted,retained.TokenIds,"capacity output owned after all Dispose");Zero(loader.Budget,"capacity final");loader.Budget.CpuScheduler.Dispose();
        Console.WriteLine("PASS real joint512-input/160-generation/671-KV, all32 layer K+V+IDs coverage at each160 boundaries, finalEOS excluded, reset/long-short and final zero");
    }

    private static void AcceptanceConcurrent(LoadedModel model, string references, string evidence, StreamWriter output)
    {
        using var predictions=JsonDocument.Parse(File.ReadAllBytes(Path.Combine(references,"predictions.json")));
        var golden=predictions.RootElement.GetProperty("translations")[0];
        using var runtime=new RuntimeOwner(model.CreateInferenceRuntime(new(){WorkerCount=1,MaxQueuedTasks=1,MaxSessions=2}));
        var a=runtime.Value.CreateHunyuanTranslationSession(model,new(){MaxNewTokens=3},"concurrent-a");
        var b=runtime.Value.CreateHunyuanTranslationSession(model,new(){MaxNewTokens=3},"concurrent-b");
        try
        {
            var beforeA=a.Snapshot;var beforeB=b.Snapshot;
            var ta=a.Submit(new("Hello, world!"),new(){Streaming=true,RequestId="a"});
            var tb=b.Submit(Request(golden),new(){Streaming=true,RequestId="b"});
            var ea=new List<InferenceEvent>();var eb=new List<InferenceEvent>();
            var ca=Task.Run(async()=>{await foreach(var e in ta.Events)ea.Add(e);});
            var cb=Task.Run(async()=>{await foreach(var e in tb.Events)eb.Add(e);});
            var ra=Completed(ta);var rb=Completed(tb);Task.WhenAll(ca,cb).GetAwaiter().GetResult();
            Check.Sequence(new[]{17687,270,120020},ra.GeneratedTokenIds,"concurrent A frozen first2/forced last");
            Check.Sequence(Ids(golden,"generatedTokenIds").Take(2).Append(120020),rb.GeneratedTokenIds,"concurrent B frozen first2/forced last");
            Check.True(ta.TaskId!=tb.TaskId && ta.Snapshot.SessionId!=tb.Snapshot.SessionId && ta.Snapshot.SequenceId!=tb.Snapshot.SequenceId,"concurrent task/session/sequence independence");
            VerifyConcurrent(ta,ea,beforeA,ra);VerifyConcurrent(tb,eb,beforeB,rb);
            foreach(var task in new[]{ta,tb})
            {
                var work=Field(task,"_work");
                Check.Equal(0,(int)InheritedField(work,"_bufferedData"),"drained buffered event ledger");
                var events=(System.Threading.Channels.Channel<InferenceEvent>)InheritedField(work,"_events");
                Check.True(events.Reader.Completion.IsCompletedSuccessfully && !events.Reader.TryRead(out _),"terminal channel drained, no retained event items");
                Check.True(!task.Cancel(),"postcompletion cancel cannot erase committed KV");
            }
            Check.Equal(ra.CacheCount,a.Snapshot.CachedTokenCount,"A committed cache after late cancel");Check.Equal(rb.CacheCount,b.Snapshot.CachedTokenCount,"B committed cache after late cancel");
            WriteResult(output,"concurrent-a",ra);WriteResult(output,"concurrent-b",rb);
            File.WriteAllText(Path.Combine(evidence,"event-ownership.json"),new JsonObject{["aTask"]=ta.TaskId.Value.ToString(),["bTask"]=tb.TaskId.Value.ToString(),["aSession"]=ta.Snapshot.SessionId.Value.ToString(),["bSession"]=tb.Snapshot.SessionId.Value.ToString(),["aEvents"]=ea.Count,["bEvents"]=eb.Count,["bufferedAfterDrain"]=0}.ToJsonString());Drained(runtime.Value);
        }
        finally{a.DisposeAsync().AsTask().GetAwaiter().GetResult();b.DisposeAsync().AsTask().GetAwaiter().GetResult();}
        Console.WriteLine("PASS concurrent different-source task/session/sequence/revision/delta streams, final buffered-data/channel drain zero and late-cancel KV preservation");
    }
    private static void VerifyConcurrent(InferenceTask<HunyuanTranslationResult> task,List<InferenceEvent> events,InferenceSessionSnapshot before,HunyuanTranslationResult result)
    {
        Check.Equal(4,events.Count,"3 generated + terminal");var identity=task.Snapshot;
        for(int i=0;i<events.Count;i++)
        {
            var e=events[i];bool terminal=i==events.Count-1;
            Check.Equal(identity.TaskId,e.TaskId,"event task owner");Check.Equal(identity.SessionId,e.SessionId,"event session owner");Check.Equal(identity.SequenceId,e.SequenceId,"event sequence owner");Check.Equal((long)i,e.EventIndex,"event index");
            Check.Equal(terminal,e.IsTerminal,"terminal iff last");Check.True(e.Error is null,"event noerror");
            Check.Equal(terminal?InferenceTaskStatus.Completed:InferenceTaskStatus.Running,e.Status,"event status");Check.Equal(before.Revision+(terminal?2:1),e.Revision,"event revision");
            if(terminal)Check.True(e.Delta is null,"terminal null delta");else Check.Equal(result.GeneratedTokenIds[i].ToString(System.Globalization.CultureInfo.InvariantCulture),e.Delta!,"sample invariant ID");
        }
    }
    [UnconditionalSuppressMessage("Trimming","IL2075",Justification="JIT-only Core event ledger observation; excluded from independent public AOT consumer.")]
    private static object InheritedField(object owner,string name)
    {
        for(Type? type=owner.GetType();type is not null;type=type.BaseType)
            if(type.GetField(name,Hidden|BindingFlags.DeclaredOnly) is{} field)return field.GetValue(owner)!;
        throw new MissingFieldException(name);
    }
}
