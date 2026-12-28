using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.M2M100;
using TranslationTask = Maomi.LLM.Runtime.Inference.InferenceTask<Maomi.LLM.Runtime.Models.Translation.M2M100.M2M100TranslationResult>;

static partial class Suite
{
    private static readonly M2M100TranslationRequest Hello = new("Hello, world!");
    private static readonly TimeSpan Deadline = TimeSpan.FromMinutes(2);

    internal static async Task Filtered(string path)
    {
        var options = new M2M100TranslationSessionOptions { MaxProjectionThreads = 1 };
        var baseline = new ModelLoader(new() { MaxControlledBytes = 6L << 30, MaxCpuConcurrency = 2 },
            adapters: new(M2M100TranslationRuntime.BatchedAdapter));
        M2M100TranslationResult reference;
        long batchedBytes;
        using (baseline.CpuScheduler)
        using (var model = baseline.Load(path))
        using (var direct = model.CreateM2M100TranslationSession(options))
        {
            batchedBytes = model.ControlledBytes;
            reference = direct.Run(Hello);
        }
        Check.Equal(0L, baseline.Budget.ReservedBytes, "baseline unload");

        var loader = new ModelLoader(new() { MaxControlledBytes = 6L << 30, MaxCpuConcurrency = 2 },
            adapters: new(M2M100TranslationRuntime.FilteredAdapter));
        using var scheduler = loader.CpuScheduler;
        using (var model = loader.Load(path))
        {
            // AVX-VNNI replaces the 250 MiB shared panel with the smaller search index.
            // Hosts without the filter must still have the full batched projection available.
            var profile = (M2M100Profile)model.Descriptor.ValidatedProfile!;
            if (profile.FilterVocabulary)
                Check.Equal(true, batchedBytes - model.ControlledBytes >= 120L << 20, "single vocabulary representation");
            else
                Check.Equal(batchedBytes, model.ControlledBytes, "batched fallback reservation");
            using var direct = model.CreateM2M100TranslationSession(options);
            var single = direct.Run(Hello);
            Check.Equal(reference.Text, single.Text, "filtered single-row text");
            Check.Equal(true, reference.TokenIds.SequenceEqual(single.TokenIds), "filtered single-row IDs");
            if (profile.ForceDecoderLanguage)
                await MixedTargetLanguages(model, options, direct);
            await using var runtime = model.CreateInferenceRuntime(new()
            {
                WorkerCount = 2, MaxQueuedTasks = 8, MaxOperationStateBytes = 96L << 20
            });
            await using var cancelled = runtime.CreateM2M100TranslationSession(model, options);
            await using var sibling = runtime.CreateM2M100TranslationSession(model, options);
            await using var limited = runtime.CreateM2M100TranslationSession(model, options with { MaxNewTokens = 3 });
            var task = cancelled.Submit(new("Please save the changes before you restart the computer."), new() { Streaming = true });
            var peer = sibling.Submit(Hello);
            var shortTask = limited.Submit(Hello);
            using var deadline = new CancellationTokenSource(Deadline);
            await foreach (var item in task.Events.WithCancellation(deadline.Token))
                if (!item.IsTerminal && int.TryParse(item.Delta, out _)) task.Cancel();
            await Failure(task, cancelled, InferenceTaskStatus.Cancelled, InferenceFailureReason.Cancelled);
            var output = await Success(peer);
            Check.Equal(reference.Text, output.Text, "filtered sibling text");
            Check.Equal(true, reference.GeneratedTokenIds.SequenceEqual(output.GeneratedTokenIds), "filtered sibling ids");
            Check.Equal(true, (await Success(shortTask)).ReachedTokenLimit, "filtered forced EOS");
            var retry = await Success(cancelled.Submit(Hello));
            Check.Equal(true, reference.TokenIds.SequenceEqual(retry.TokenIds), "filtered retry");
        }
        Check.Equal(0L, loader.Budget.ReservedBytes, "filtered unload");
        Check.Equal(0, scheduler.ActiveCompute, "filtered permits");
        Console.WriteLine("PASS filtered vocabulary, cancellation, peer, forced EOS, retry and unload");
    }

    private static async Task MixedTargetLanguages(LoadedModel model, M2M100TranslationSessionOptions options,
        M2M100TranslationSession direct)
    {
        (M2M100TranslationRequest Request, int LanguageId)[] cases =
        [
            (new("Good morning.", TargetLanguage: "fr"), 128028),
            (new("The train is late.", TargetLanguage: "ja"), 128046),
            (new("Good morning.", TargetLanguage: "zh"), 128102),
            (new("Please open the door.", TargetLanguage: "de"), 128020)
        ];
        var expected = cases.Select(c => direct.Run(c.Request)).ToArray();

        // Queue all four requests before the single FIFO worker resumes. With two
        // permits the first pair advances to token selection while the second pair
        // queues its forced language steps, producing a mixed decoder group.
        await using var runtime = model.CreateInferenceRuntime(new()
        {
            WorkerCount = 1, MaxQueuedTasks = cases.Length, MaxOperationStateBytes = 96L << 20
        });
        var observer = new Observer();
        await using var blocker = new M2M100TranslationInferenceSession(runtime, model,
            new(model, options with { MaxNewTokens = 1 }, observer), null);
        await using var french = runtime.CreateM2M100TranslationSession(model, options);
        await using var japanese = runtime.CreateM2M100TranslationSession(model, options);
        await using var chinese = runtime.CreateM2M100TranslationSession(model, options);
        await using var german = runtime.CreateM2M100TranslationSession(model, options);
        var sessions = new[] { french, japanese, chinese, german };
        using var gate = new Barrier();
        gate.Arm(observer, M2M100Checkpoint.BeforeEncoder);
        var blocked = blocker.Submit(Hello);
        await gate.Entered;
        var tasks = sessions.Select((session, i) => session.Submit(cases[i].Request)).ToArray();
        gate.Release();
        await Success(blocked);
        for (int i = 0; i < cases.Length; i++)
        {
            var result = await Success(tasks[i]);
            string language = cases[i].Request.TargetLanguage;
            Check.Equal(cases[i].LanguageId, result.GeneratedTokenIds[0], language + " forced language");
            Check.Sequence(expected[i].TokenIds, result.TokenIds, language + " complete decoder sequence");
            Check.Equal(expected[i].Text, result.Text, language + " translation");
            Check.Equal(expected[i].SourceTokenCount, result.SourceTokenCount, language + " source tokens");
            Check.Equal(expected[i].ReachedTokenLimit, result.ReachedTokenLimit, language + " token limit");
            Check.Equal(expected[i].GeneratedTokenCount, sessions[i].Snapshot.CachedTokenCount, language + " KV count");
        }
        Console.WriteLine("PASS mixed forced language steps and single-row parity for fr, ja, zh and de");
    }

    internal static async Task Lifecycle(string models, string reference, string profile)
    {
        var sha = profile switch { "m2m100-418m" => LargeSha256, "small100" => SmallSha256, _ => throw new ArgumentException("profile") };
        var index = File.ReadAllBytes(Path.Combine(reference, "index.json"));
        Check.Equal(IndexSha256, Digest(index), "index");
        using var refs = JsonDocument.Parse(index);
        var files = refs.RootElement.GetProperty("files");
        using var fixture = JsonDocument.Parse(File.ReadAllBytes(VerifyReference(files, reference, profile + "/fixture.json")));
        using var predictions = JsonDocument.Parse(File.ReadAllBytes(VerifyReference(files, reference, profile + "/predictions.json")));
        int[] ids = Ids(fixture.RootElement, "generate_ids");
        var loader = CreateLoader(sha);
        using var model = loader.Load(Path.Combine(models, profile, "maomi-m2m100-f32", "model.safetensors"));
        var program = new M2M100TranslationProgram(model);
        var options = new InferenceRuntimeOptions { WorkerCount = 1, MaxQueuedTasks = 1, MaxSessions = 4,
            MaxWorkspaceBytes = program.WorkspaceBytes, MaxOperationStateBytes = program.OperationStateBytes, MaxTerminalRecords = 4 };
        await Admission(loader, model, options);
        await Cancellation(model, options, ids);
        await Requests(model, options, ids, predictions.RootElement);
        await RealInputLimits(model, options);
        await CloseActive(model, options);
        var retained = await CloseModel(model, options, ids);
        CheckResultSnapshots(retained, ids, Text(fixture.RootElement, "output"));
        var budget = loader.Budget;
        Check.Equal(0L, budget.ReservedBytes, "final controlled bytes");
        Check.Equal(0, budget.ActiveSessions, "post-close session slots");
        var cpu = budget.CpuScheduler;
        Check.Equal(0, cpu.ActiveCompute, "post-close compute");
        Check.Equal(0, cpu.QueuedOperations, "post-close queue");
        bool ran = false;
        cpu.Execute(_ => ran = true);
        Check.Equal(true, ran, "host-owned scheduler usable after all other owners close");
        cpu.Dispose();
        Console.WriteLine($"PASS {profile} all lifecycle gates; final bytes/sessions/CPU active/queued=0");
    }

    private sealed class Observer : IM2M100Trace
    {
        internal Action<M2M100Checkpoint, int>? At;
        public void Checkpoint(M2M100Checkpoint point, int index) => Volatile.Read(ref At)?.Invoke(point, index);
    }

    // A one-shot checkpoint. Only the test thread controls the gate. Disposal also releases it on assertion failure.
    private sealed class Barrier : IDisposable
    {
        private readonly ManualResetEventSlim _release = new();
        private readonly TaskCompletionSource _entered = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private int _seen;
        internal void Arm(Observer observer, M2M100Checkpoint point, int? index = null)
        {
            observer.At = (p, i) =>
            {
                if (p != point || (index.HasValue && index != i) || Interlocked.Exchange(ref _seen, 1) != 0) return;
                _entered.SetResult();
                if (!_release.Wait(Deadline)) throw new TimeoutException($"Unreleased {p}:{i}");
            };
        }
        internal Task Entered => _entered.Task.WaitAsync(Deadline);
        internal void Release() => _release.Set();
        public void Dispose() => Release();
    }

    private static async Task<M2M100TranslationResult> Success(TranslationTask task)
    {
        var result = await task.Completion.WaitAsync(Deadline);
        Check.Equal(InferenceTaskStatus.Completed, result.Status, $"completion {result.Error}");
        return result.Output ?? throw new InvalidDataException("Missing output.");
    }

    private static async Task Failure(TranslationTask task, M2M100TranslationInferenceSession session,
        InferenceTaskStatus status, InferenceFailureReason reason)
    {
        var result = await task.Completion.WaitAsync(Deadline);
        Check.Equal(status, result.Status, $"unexpected failure {result.Error}");
        Check.Equal(reason, result.Error!.Reason, "failure reason");
        Check.Equal(null, result.Output, "failed task output");
        Check.Equal(false, session.Snapshot.Busy, "writer release");
        Check.Equal(0, session.Snapshot.CachedTokenCount, "rollback committed KV");
    }

    private static async Task Retry(M2M100TranslationInferenceSession session, int[] ids)
    {
        var before = session.Snapshot;
        var task = session.Submit(Hello, new() { ExpectedRevision = before.Revision });
        var output = await Success(task);
        Check.Sequence(ids, output.TokenIds, "clean Hello retry");
        Check.Equal(true, before.SequenceId != task.Snapshot.SequenceId, "independent retry sequence");
        Check.Equal(ids.Length - 1, session.Snapshot.CachedTokenCount, "retry cache");
        Check.Equal(false, task.Cancel(), "post-commit cancellation refused");
    }

    private static void Busy(M2M100TranslationInferenceSession session)
    {
        var before = session.Snapshot;
        Check.Equal(true, before.Busy, "writer active");
        Check.ThrowsEngine(EngineError.SessionBusy, () => session.Submit(Hello, new() { ExpectedRevision = -1 }), "Busy precedes stale revision");
        Check.Equal(before, session.Snapshot, "Busy rejection unchanged");
    }

    private static async Task Cancellation(LoadedModel model, InferenceRuntimeOptions options, int[] ids)
    {
        var observer = new Observer();
        var clock = new TestClock();
        await using var runtime = model.CreateInferenceRuntime(options, clock);
        await using var session = new M2M100TranslationInferenceSession(runtime, model, new(model, new(), observer), "cancel");
        foreach (var (point, index) in new (M2M100Checkpoint,int?)[] {
            (M2M100Checkpoint.EncoderLayer,1),(M2M100Checkpoint.AfterEncoder,0),(M2M100Checkpoint.DecoderLayer,1),
            (M2M100Checkpoint.AfterDecoder,1),(M2M100Checkpoint.BeforePublish,null),(M2M100Checkpoint.Disposed,0) })
        {
            using var gate = new Barrier();
            gate.Arm(observer, point, index);
            var task = session.Submit(Hello);
            await gate.Entered;
            Busy(session);
            Check.Equal(true, task.Cancel(), "cancel at " + point);
            Check.Equal(false, task.Completion.IsCompleted, "Completion before release " + point);
            gate.Release();
            await Failure(task, session, InferenceTaskStatus.Cancelled, InferenceFailureReason.Cancelled);
            await Retry(session, ids);
            Console.WriteLine($"PASS cancellation at {point}:{index}, rollback and successful same-session retry");
        }
        foreach (var point in new[] { M2M100Checkpoint.DecoderLayer, M2M100Checkpoint.Disposed })
        {
            int once = 0;
            observer.At = (p, i) => { if (p == point && Interlocked.Exchange(ref once, 1) == 0) throw new InvalidDataException("injected " + point); };
            await Failure(session.Submit(Hello), session, InferenceTaskStatus.Failed, InferenceFailureReason.ProgramError);
            await Retry(session, ids);
        }
        using (var gate = new Barrier())
        {
            gate.Arm(observer, M2M100Checkpoint.EncoderLayer, 1);
            var running = session.Submit(Hello, new() { Timeout = TimeSpan.FromMinutes(1) });
            await gate.Entered;
            clock.Fire();
            Check.Equal(true, running.Snapshot.CancellationRequested, "running timeout signalled");
            Check.Equal(false, running.Completion.IsCompleted, "running timeout must join checkpoint");
            gate.Release();
            await Failure(running, session, InferenceTaskStatus.TimedOut, InferenceFailureReason.Timeout);
            await Retry(session, ids);
        }
        // Release cleanup and request cancellation concurrently. Validate both legal outcomes at commit.
        using (var gate = new Barrier())
        {
            gate.Arm(observer, M2M100Checkpoint.Disposed);
            var race = session.Submit(Hello);
            await gate.Entered;
            var cancel = Task.Run(() => { gate.Release(); return race.Cancel(); });
            var done = await race.Completion.WaitAsync(Deadline);
            if (await cancel) await Failure(race, session, InferenceTaskStatus.Cancelled, InferenceFailureReason.Cancelled);
            else
            {
                Check.Sequence(ids, (await Success(race)).TokenIds, "winning commit");
                Check.Equal(ids.Length - 1, session.Snapshot.CachedTokenCount, "winning cache");
            }
            Console.WriteLine($"PASS cancellation/disposal race coherent winner={done.Status}");
        }
        Console.WriteLine("PASS injected decoder/disposal faults and running timeout with rollback/retry");
    }

    // One live one-shot timer per timeout scenario. Trigger its registered Core callback on demand.
    private sealed class TestClock : TimeProvider
    {
        private TestTimer? _timer;
        private sealed class TestTimer(TimerCallback callback, object? state) : ITimer
        {
            private int _closed;
            public void Fire() { if (Volatile.Read(ref _closed) == 0) callback(state); }
            public void Dispose() => Interlocked.Exchange(ref _closed, 1);
            public ValueTask DisposeAsync() { Dispose(); return ValueTask.CompletedTask; }
            public bool Change(TimeSpan dueTime, TimeSpan period) => throw new NotSupportedException();
        }
        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        {
            Check.Equal(Timeout.InfiniteTimeSpan, period, "one-shot deadline");
            return _timer = new(callback, state);
        }
        internal void Fire() => (_timer ?? throw new InvalidOperationException("Missing timer")).Fire();
    }
}
