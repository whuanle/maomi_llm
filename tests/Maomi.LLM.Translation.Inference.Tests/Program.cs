using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Marian;
using Maomi.LLM.Runtime.State;

// No friend identity, reflection or internal APIs. This is also the Windows AOT consumer.
string root = args.Length == 0 ? "G:/models/maomi-bench" : args[0];
await Checks.Run(root);
Console.WriteLine($"PASS public Marian consumer; DynamicCode={RuntimeFeature.IsDynamicCodeSupported}; final resources=0");

static class Checks
{
    internal static void Require(bool condition, string message) { if (!condition) throw new InvalidDataException(message); }
    private static ModelLoader Loader() => new(new() { MaxControlledBytes = 1024L * 1024 * 1024, MaxCpuConcurrency = 2 },
        adapters: new ModelAdapterRegistry(MarianTranslationRuntime.Adapter));
    private static T Throws<T>(Action action) where T : Exception
    { try { action(); } catch (T e) { return e; } throw new InvalidDataException($"Expected {typeof(T).Name}"); }
    private static async Task<MarianTranslationResult> Success(InferenceTask<MarianTranslationResult> task)
    { var r = await task.Completion; Require(r.Status == InferenceTaskStatus.Completed, $"Task failed: {r.Error}"); return r.Output!; }
    internal static async Task Run(string root)
    {
        string[] precisions = ["f32", "f16", "q8_0"];
        string[] hashes = ["a699f3469067079dc1fe20f6431bd7853ef3a2feb9ecf9bcab5179f8a1be5e63", "a341c486ce21b26f81f62b5ec3223d00132ad08342e3119c6e6befb8ad335fbd", "5abeccb151d6778d8cb632367d038fc7b8d345af469a573833185afaf637a2b2"];
        for (int p = 0; p < precisions.Length; p++)
        {
            string path = Path.Combine(root, "opus-mt-en-zh", "gguf", $"maomi-marian-en-zh-{precisions[p]}.gguf");
            using (var stream = File.OpenRead(path)) Require(Convert.ToHexStringLower(SHA256.HashData(stream)) == hashes[p], "Complete model SHA mismatch.");
            var loader = Loader();
            using (var model = loader.Load(path))
            {
                Console.WriteLine($"actual kernels={model.Kernels.Mode}, FMA={model.Kernels.UsesFma}");
                Require(new MarianTranslationProgram(model).WorkspaceBytes <= 1024 * 1024, "Marian worker scratch exceeds 1 MiB.");
                await Facade(model);
                if (p == 2) { await Scheduling(model); await Rollback(model); await Queued(loader, model); await Shutdown(loader, model); }
            }
            Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0, "Public consumer leaked model resources.");
            loader.CpuScheduler.Dispose();
            using var translator = MarianTranslationRuntime.Load(path);
            Require(translator.Translate("Hello, world!") == "世间之旅", $"Convenience translation changed for {precisions[p]}.");
            Console.WriteLine($"PASS public {precisions[p]} independent-source, result/event attribution, reset, immutable snapshots and limits");
        }
    }
    private static async Task Facade(LoadedModel model)
    {
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxQueuedTasks = 8, StreamBufferCapacity = 256 });
        await using var a = runtime.CreateMarianTranslationSession(model, conversationId: "a");
        await using var b = runtime.CreateMarianTranslationSession(model, conversationId: "b");
        var ta = a.Submit("Hello, world!", new() { Streaming = true, RequestId = "hello", ExpectedRevision = a.Snapshot.Revision });
        var tb = b.Submit("The server uses TCP port 8080.", new() { Streaming = true, RequestId = "tcp" });
        var ea = ReadEvents(ta); var eb = ReadEvents(tb);
        var hello = await Success(ta); var tcp = await Success(tb);
        var eventsA = await ea; var eventsB = await eb;
        Require(hello.Text == "世间之旅" && hello.TokenIds.SequenceEqual(new[] { 65000, 8, 4402, 2072, 873, 13356, 0 }), "Frozen Hello changed.");
        Require(!hello.ForcedEos && hello.GeneratedTokenCount == 6 && hello.SourceTokenCount == 6 && hello.InputTokenCount == 6, "Natural EOS statistics.");
        Require(a.Snapshot.CachedTokenCount == 6 && b.Snapshot.CachedTokenCount == tcp.GeneratedTokenCount, "KV includes a sampled-but-unforwarded EOS.");
        Require(eventsA.Count(e => !e.IsTerminal) == hello.GeneratedTokenCount && eventsA.Last().IsTerminal, "Token event/terminal coverage.");
        Require(eventsB.Last().Status == InferenceTaskStatus.Completed, "Independent terminal event status.");
        Require(eventsA.Where(e => !e.IsTerminal).Select(e => int.Parse(e.Delta!)).SequenceEqual(hello.GeneratedTokenIds), "Stream token IDs mismatch.");
        Require(!ta.Cancel() && ta.Snapshot.Status == InferenceTaskStatus.Completed, "Late cancel changed success.");
        var old = a.Snapshot;
        Require(Throws<EngineException>(() => a.Submit("ignored", new() { ExpectedRevision = old.Revision - 1 })).Code == EngineError.StaleSessionRevision, "Stale revision error.");
        Require(a.Snapshot == old, "Stale request reset committed state.");
        var other = await Success(a.Submit("The server uses TCP port 8080.", new() { ExpectedRevision = old.Revision }));
        Require(other.TokenIds.SequenceEqual(tcp.TokenIds) && a.Snapshot.SequenceId != old.SequenceId && a.Snapshot.Revision == old.Revision + 2, "Cross-source reset isolation/revision.");
        for (int i = 0; i < 2; i++) Require((await Success(a.Submit("Hello, world!"))).TokenIds.SequenceEqual(hello.TokenIds), "Same sentence repeat changed.");
        // Exactly 512 source tokens; exercise maximum cross length followed by a short source.
        var longResult = await Success(a.Submit(string.Join(' ', Enumerable.Repeat("hello", 510))));
        Require(longResult.SourceTokenCount == 512 && longResult.GeneratedTokenCount == 160 && longResult.ForcedEos && longResult.TokenIds[^1] == 0, "512-token execution/EOS limit.");
        Require(a.Snapshot.CachedTokenCount == longResult.GeneratedTokenCount, "Long request effective KV length.");
        Require((await Success(a.Submit("Hello, world!"))).TokenIds.SequenceEqual(hello.TokenIds), "Long source contaminated short cross KV.");
        Console.WriteLine($"512-source result generated={longResult.GeneratedTokenCount}, forced={longResult.ForcedEos}, tokens={string.Join(',', longResult.TokenIds)}");
        await using var limited = runtime.CreateMarianTranslationSession(model, new() { MaxNewTokens = 1 });
        var one = await Success(limited.Submit("Hello, world!"));
        Require(one.TokenIds.SequenceEqual(new[] { 65000, 0 }) && one.GeneratedTokenIds.SequenceEqual(new[] { 0 }) && one.ForcedEos && one.ReachedTokenLimit && limited.Snapshot.CachedTokenCount == 1, "MaxNewTokens=1/forced EOS/cache.");
        using (var synchronous = model.CreateMarianTranslationSession())
            model.CpuScheduler.Execute(ct => Throws<InvalidOperationException>(() => synchronous.Run("Hello")));
        var ids = new List<int> { 65000, 8, 0 }; var owned = new MarianTranslationResult("owned", ids, 2, 2, false); ids.Clear();
        Require(owned.TokenIds.Count == 3 && owned.GeneratedTokenIds.Count == 2, "Output aliases caller list.");
        Require(Throws<NotSupportedException>(() => ((IList<int>)owned.TokenIds)[0] = 1) is not null, "Mutable output tokens.");
        await a.DisposeAsync(); Require(hello.GeneratedTokenIds.Count == 6 && hello.Text == "世间之旅", "Dispose invalidated result.");
        static async Task<List<InferenceEvent>> ReadEvents(InferenceTask<MarianTranslationResult> task)
        {
            List<InferenceEvent> events = [];
            await foreach (var e in task.Events)
            {
                Require(e.TaskId == task.TaskId && e.SessionId == task.Snapshot.SessionId && e.SequenceId == task.Snapshot.SequenceId && e.EventIndex == events.Count, "Event attribution/order."); events.Add(e);
            }
            return events;
        }
    }
    private static KvCacheLayout Layout() => new(6, 8, 64, 160, KvCacheElementType.Float32);
    private static async Task Scheduling(LoadedModel model)
    {
        using var entered = new ManualResetEventSlim(); using var release = new ManualResetEventSlim();
        List<(InferenceTaskId Id, int Step)> order = [];
        Dictionary<InferenceTaskId, (int Count, byte[][] Rows)> prefixes = [];
        var program = new ObservedProgram(model, (step, c) =>
        {
            if (order.Count == 0) { entered.Set(); Require(release.Wait(TimeSpan.FromSeconds(30)), "Fairness barrier timed out."); }
            order.Add((c.TaskId, step)); VerifyKv(step, c);
            int count = c.Cache.ValidTokenCount;
            prefixes.TryGetValue(c.TaskId, out var previous);
            Require(count == previous.Count || count == previous.Count + 1, "Self KV effective length jumped.");
            byte[][] rows = new byte[12][];
            for (int layer = 0; layer < 6; layer++)
            {
                rows[layer * 2] = new byte[count * 512 * 4]; rows[layer * 2 + 1] = new byte[count * 512 * 4];
                c.Cache.ReadKeys(layer, 0, rows[layer * 2]); c.Cache.ReadValues(layer, 0, rows[layer * 2 + 1]);
            }
            if (previous.Rows is not null)
                for (int i = 0; i < rows.Length; i++) Require(rows[i].AsSpan(0, previous.Count * 512 * 4).SequenceEqual(previous.Rows[i]), "A decoder step overwrote its prior self KV prefix.");
            prefixes[c.TaskId] = (count, rows);
            if (count > 0)
            {
                Span<int> ids = stackalloc int[count]; c.Cache.ReadTokenIds(0, ids);
                Require(ids[0] == 65000 && !ids[1..].Contains(0), "Sampled final EOS was incorrectly forwarded into KV.");
                for (int i = 0; i < rows.Length; i++)
                    Require(MemoryMarshal.Cast<byte, float>(rows[i].AsSpan((count - 1) * 512 * 4)).ToArray().Any(v => v != 0), "Layer's newly valid self KV row was not written.");
            }
        });
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 4 });
        await using var a = runtime.CreateSession(model, MarianTranslationRuntime.Adapter, program, new() { KvCacheLayout = Layout() });
        await using var b = runtime.CreateSession(model, MarianTranslationRuntime.Adapter, program, new() { KvCacheLayout = Layout() });
        var ta = a.Submit("Hello, world!");
        try
        {
            Require(entered.Wait(TimeSpan.FromSeconds(30)), "Encoder not observed.");
            var before = a.Snapshot;
            Require(Throws<EngineException>(() => a.Submit("different source")).Code == EngineError.SessionBusy, "Same-session Busy.");
            Require(Throws<EngineException>(() => a.ResetSession()).Code == EngineError.SessionBusy && a.Snapshot == before, "Busy Reset mutated active state.");
            var tb = b.Submit("The server uses TCP port 8080."); release.Set();
            await Success(ta); await Success(tb);
            Require(order[0].Id == ta.TaskId && order[1].Id == tb.TaskId && order[2].Id == ta.TaskId, "Encoder/token yields did not give other task a turn.");
            Require(order.Count(x => x.Id == ta.TaskId) == 8, "Expected encoder+6 decoder+publish steps.");
        }
        finally { release.Set(); }
        Console.WriteLine("PASS public FIFO yield fairness; per-layer self KV F32 token-major, valid coverage and token IDs");
    }
    private static void VerifyKv(int step, InferenceContext c)
    {
        int count = Math.Min(step, 6); // This observer uses Hello only for its first session; TCP may have more tokens.
        Require(c.Cache.ValidTokenCount >= count, "Missing decoder KV advance.");
        if (step == 0) { Require(c.Cache.ValidTokenCount == 0, "Encoder length entered decoder cache."); return; }
        Span<byte> row = stackalloc byte[512 * 4];
        for (int layer = 0; layer < 6; layer++)
        {
            c.Cache.ReadKeys(layer, 0, row); foreach (float v in MemoryMarshal.Cast<byte, float>(row)) Require(float.IsFinite(v), "Nonfinite K.");
            c.Cache.ReadValues(layer, 0, row); foreach (float v in MemoryMarshal.Cast<byte, float>(row)) Require(float.IsFinite(v), "Nonfinite V.");
        }
        Span<int> ids = stackalloc int[1]; c.Cache.ReadTokenIds(0, ids); Require(ids[0] == 65000, "Start input KV token ID missing.");
    }
    private static async Task Rollback(LoadedModel model)
    {
        foreach (int stopAt in new[] { 0, 1, 3, 7, 8 })
        {
            using var entered = new ManualResetEventSlim(); using var release = new ManualResetEventSlim();
            var program = new ObservedProgram(model, (step, c) =>
            { if (step == stopAt) { entered.Set(); Require(release.Wait(TimeSpan.FromSeconds(30)), "Cancel barrier timed out."); } }, stopAt == 8 ? () => { entered.Set(); Require(release.Wait(TimeSpan.FromSeconds(30)), "Dispose barrier timed out."); } : null);
            await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1 });
            await using var session = runtime.CreateSession(model, MarianTranslationRuntime.Adapter, program, new() { KvCacheLayout = Layout() });
            var t = session.Submit("Hello, world!");
            try
            {
                Require(entered.Wait(TimeSpan.FromSeconds(30)), $"Missing cancellation boundary {stopAt}"); t.Cancel(); release.Set();
                var r = await t.Completion;
                Require(r.Status == InferenceTaskStatus.Cancelled && r.Output is null && session.Snapshot.CachedTokenCount == 0 && session.Snapshot.Revision == 0, "Cancellation committed partial state.");
                Require((await Success(session.Submit("Hello, world!"))).Text == "世间之旅", "Rollback retry failed.");
            }
            finally { release.Set(); }
        }
        await using var slowRuntime = model.CreateInferenceRuntime(new() { WorkerCount = 1, StreamBufferCapacity = 1 });
        await using var slow = slowRuntime.CreateMarianTranslationSession(model);
        var failure = await slow.Submit("Hello, world!", new() { Streaming = true }).Completion;
        Require(failure.Error?.Reason == InferenceFailureReason.SlowConsumer && slow.Snapshot.CachedTokenCount == 0, "Slow consumer retained self KV.");
        var timed = await slow.Submit("Hello, world!", new() { Timeout = TimeSpan.Zero }).Completion;
        Require(timed.Status == InferenceTaskStatus.TimedOut && slow.Snapshot.CachedTokenCount == 0, "Timeout leaked self KV.");
        var invalid = await slow.Submit(new string('x', 65537)).Completion;
        Require(invalid.Error?.Code == EngineError.InputLimitExceeded && slow.Snapshot.CachedTokenCount == 0, "Input failure did not roll back.");
        Require((await Success(slow.Submit("Hello, world!"))).Text == "世间之旅", "Failure recovery.");
        var clock = new StepClock();
        var timeoutProgram = new ObservedProgram(model, (step, c) => { if (step == 3) clock.Advance(); });
        await using var deadlineRuntime = model.CreateInferenceRuntime(new() { WorkerCount = 1 }, clock);
        await using var deadlineSession = deadlineRuntime.CreateSession(model, MarianTranslationRuntime.Adapter, timeoutProgram, new() { KvCacheLayout = Layout() });
        var deadline = await deadlineSession.Submit("Hello, world!", new() { Timeout = TimeSpan.FromMinutes(1) }).Completion;
        Require(deadline.Status == InferenceTaskStatus.TimedOut && deadlineSession.Snapshot.CachedTokenCount == 0, "Mid-decoder deadline failed to roll back.");
        Console.WriteLine("PASS public encoder/decoder/publish/disposal cancellation, commit race, slow stream, timeout and retries");
    }
    private static async Task Queued(ModelLoader loader, LoadedModel model)
    {
        using var held = new ManualResetEventSlim(); using var release = new ManualResetEventSlim();
        // Occupy BOTH request permits, so no inference worker can create operations or rent scratch.
        Task[] holders = Enumerable.Range(0, 2).Select(_ => Task.Run(() => loader.CpuScheduler.Execute(ct => { held.Set(); Require(release.Wait(TimeSpan.FromSeconds(30)), "CPU hold timeout."); }))).ToArray();
        Require(SpinWait.SpinUntil(() => loader.CpuScheduler.ActiveCompute == 2, TimeSpan.FromSeconds(30)), "CPU permits were not held.");
        var program = new ObservedProgram(model, null);
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 2 });
        await using var a = runtime.CreateSession(model, MarianTranslationRuntime.Adapter, program, new() { KvCacheLayout = Layout() });
        await using var b = runtime.CreateSession(model, MarianTranslationRuntime.Adapter, program, new() { KvCacheLayout = Layout() });
        var first = a.Submit("Hello, world!"); var second = b.Submit("Hello, world!");
        try
        {
            Require(program.Created == 0 && a.Snapshot.CachedTokenCount == 0 && b.Snapshot.CachedTokenCount == 0, "Waiting task allocated operation/KV before CPU admission.");
            second.Cancel(); release.Set(); await Task.WhenAll(holders); await Success(first);
            Require((await second.Completion).Status == InferenceTaskStatus.Cancelled, "Queued cancellation.");
        }
        finally { release.Set(); await Task.WhenAll(holders); }
        Console.WriteLine("PASS queued tasks own no old workspace/operation before CPU admission");
    }
    private static async Task Shutdown(ModelLoader loader, LoadedModel model)
    {
        var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1 });
        var survivor = runtime.CreateMarianTranslationSession(model);
        model.Dispose(); Throws<EngineException>(() => runtime.CreateMarianTranslationSession(model));
        Require((await Success(survivor.Submit("Hello, world!"))).Text == "世间之旅", "Owner close invalidated existing lease.");
        var active = survivor.Submit(string.Join(' ', Enumerable.Repeat("hello", 510)));
        await runtime.DisposeAsync();
        Require((await active.Completion).Status == InferenceTaskStatus.Cancelled && runtime.ActiveTaskCount == 0 && runtime.SessionCount == 0 && loader.Budget.ReservedBytes == 0, "Runtime close did not cancel/join/free.");
        Console.WriteLine("PASS owner lease survival and active runtime shutdown to zero");
    }
    private sealed class StepClock : TimeProvider
    {
        private readonly DateTimeOffset _start = DateTimeOffset.UtcNow;
        private int _advanced;
        public override DateTimeOffset GetUtcNow() => _start.AddMinutes(Volatile.Read(ref _advanced));
        internal void Advance() => Volatile.Write(ref _advanced, 2);
    }
    private delegate void Observer(int step, InferenceContext context);
    private sealed class ObservedProgram(LoadedModel model, Observer? observer, Action? disposing = null) : InferenceProgram<string, MarianTranslationResult>
    {
        private readonly MarianTranslationProgram _inner = new(model);
        internal int Created;
        public override int WorkspaceBytes => _inner.WorkspaceBytes;
        public override long OperationStateBytes => _inner.OperationStateBytes + 256;
        public override long GetInputBytes(string input) => _inner.GetInputBytes(input);
        public override InferenceOperation<MarianTranslationResult> CreateOperation(string input)
        { Interlocked.Increment(ref Created); return new ObservedOperation(_inner.CreateOperation(input), observer, disposing); }
    }
    private sealed class ObservedOperation(InferenceOperation<MarianTranslationResult> inner, Observer? observer, Action? disposing) : InferenceOperation<MarianTranslationResult>
    {
        private int _step;
        public override InferenceStep<MarianTranslationResult> ExecuteStep(InferenceContext context, CancellationToken ct)
        { var result = inner.ExecuteStep(context, ct); observer?.Invoke(_step++, context); return result; }
        public override void Dispose() { inner.Dispose(); disposing?.Invoke(); }
    }
}

