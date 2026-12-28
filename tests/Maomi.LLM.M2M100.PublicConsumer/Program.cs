using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.M2M100;

if (args.Length != 1) { Console.Error.WriteLine("Usage: Maomi.LLM.M2M100.PublicConsumer <models-root>"); return 2; }
Console.OutputEncoding = System.Text.Encoding.UTF8;
Console.WriteLine($"DynamicCode={RuntimeFeature.IsDynamicCodeSupported} architecture={RuntimeInformation.ProcessArchitecture}");
foreach (var (profile, sha, expected, text) in new[]
{
    ("m2m100-418m", "d968a61d41cf0367478c16e2f743df5434b8674c73e9c4401ab37fd8c9948771", new[]{2,128102,22,3051,4,7052,30,2}, "好,世界!"),
    ("small100", "e98a0e0faa43836a6fe97b90fe17e4135b9f15d60c7c08275cf4e456ac073a3d", new[]{2,22,11961,3051,4,7052,30,2}, "您好,世界!")
})
{
    var loader = new ModelLoader(new() { MaxControlledBytes = 3L << 30, ExpectedModelSha256 = sha },
        adapters: new ModelAdapterRegistry(M2M100TranslationRuntime.Adapter));
    M2M100TranslationResult snapshot;
    string path = Path.Combine(args[0], profile, "maomi-m2m100-f32", "model.safetensors");
    using (var model = loader.Load(path))
    {
        Console.WriteLine($"{profile} sha256={sha} kernels={model.Kernels.Mode} FMA={model.Kernels.UsesFma}");
        var hello = new M2M100TranslationRequest("Hello, world!");
        using (var single = model.CreateM2M100TranslationSession(new() { MaxNewTokens = 1 }))
        {
            var one = single.Run(hello);
            Require(one.TokenIds.SequenceEqual(new[] { 2, 2 }) && one.ForcedEos && one.ReachedTokenLimit &&
                single.Snapshot.CachedTokenCount == 1, "maxNewTokens=1");
        }
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 1, MaxOperationStateBytes = 80L << 20 });
        await using var session = runtime.CreateM2M100TranslationSession(model, conversationId: profile);
        var invalid = session.Submit(hello with { TargetLanguage = "invalid" });
        var failure = await invalid.Completion;
        Require(failure.Status == InferenceTaskStatus.Failed && failure.Error?.Kind == InferenceErrorKind.Argument &&
            failure.Output is null && session.Snapshot.CachedTokenCount == 0 && !session.Snapshot.Busy, "invalid input rollback");
        var before = session.Snapshot;
        var task = session.Submit(hello, new() { ExpectedRevision = before.Revision, Streaming = true, RequestId = "hello" });
        var events = new List<InferenceEvent>();
        await foreach (var item in task.Events) events.Add(item);
        var done = await task.Completion;
        var id = task.Snapshot;
        Require(done.Status == InferenceTaskStatus.Completed && id.ModelInstanceId == model.InstanceId && id.SessionId == before.SessionId &&
            id.SequenceId != before.SequenceId && id.ConversationId == profile && id.RequestId == "hello", "task ownership");
        snapshot = done.Output!;
        Require(snapshot.TokenIds.SequenceEqual(expected) && snapshot.Text == text && !snapshot.ForcedEos &&
            session.Snapshot.CachedTokenCount == expected.Length - 1, "Hello parity");
        long admissionRevision = before.Revision + 1;
        Require(id.TaskId == task.TaskId && id.Status == InferenceTaskStatus.Completed && id.Error is null &&
            done.Error is null && id.Revision == admissionRevision + 1 && id.Revision == session.Snapshot.Revision,
            "commit identity and revision");
        Require(MatchesStream(events, id, admissionRevision, expected), "event ownership, samples and terminal");
        CheckRejectedEvents(events, id, admissionRevision, expected);
        Require(!task.Cancel(), "late cancellation changed outcome");
    }
    Require(snapshot.TokenIds.SequenceEqual(expected) && snapshot.GeneratedTokenIds.SequenceEqual(expected.Skip(1)) &&
        snapshot.Text == text && loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 &&
        loader.Budget.CpuScheduler.ActiveCompute == 0 && loader.Budget.CpuScheduler.QueuedOperations == 0, "owner teardown");
    loader.Budget.CpuScheduler.Dispose();
    using var translator = M2M100TranslationRuntime.Load(path);
    Require(translator.Translate("Hello, world!") == snapshot.Text, "Convenience translation text");
    Require(translator.Session.Run(new("Hello, world!")).TokenIds.SequenceEqual(snapshot.TokenIds), "Convenience session IDs");
    Console.WriteLine($"PASS {profile} Hello=[{string.Join(',', snapshot.TokenIds)}] text={snapshot.Text} max1=[2,2] final_reserved=0");
}
return 0;

static void Require(bool ok, string message)
{
    if (!ok) throw new InvalidOperationException(message);
}

static bool MatchesStream(IReadOnlyList<InferenceEvent> events, InferenceTaskSnapshot task, long admissionRevision, int[] ids)
{
    // ids includes decoder start and EOS. There is one event per sampled ID and one terminal.
    if (events.Count != ids.Length) return false;
    for (int i = 0; i < events.Count; i++)
    {
        var item = events[i];
        bool terminal = i == events.Count - 1;
        if (item.TaskId != task.TaskId || item.SequenceId != task.SequenceId || item.SessionId != task.SessionId ||
            item.EventIndex != i || item.Error is not null || item.IsTerminal != terminal)
            return false;
        if (terminal)
        {
            if (item.Status != InferenceTaskStatus.Completed || item.Revision != task.Revision || item.Delta is not null)
                return false;
        }
        else if (item.Status != InferenceTaskStatus.Running || item.Revision != admissionRevision ||
            item.Delta != ids[i + 1].ToString(CultureInfo.InvariantCulture)) return false;
    }
    return true;
}

static void CheckRejectedEvents(List<InferenceEvent> events, InferenceTaskSnapshot task, long revision, int[] ids)
{
    var first = events[0];
    var last = events[^1];
    var error = new InferenceFailure(InferenceFailureReason.ProgramError, "negative control");
    var changes = new (int Index, InferenceEvent Replacement)[]
    {
        (0, first with { IsTerminal = true, Status = InferenceTaskStatus.Failed, Delta = null }),
        (0, first with { IsTerminal = true }), (0, first with { Status = InferenceTaskStatus.Failed }),
        (0, first with { Error = error }), (0, first with { Delta = null }), (0, first with { Revision = task.Revision }),
        (events.Count - 1, last with { IsTerminal = false }), (events.Count - 1, last with { Status = InferenceTaskStatus.Failed }),
        (events.Count - 1, last with { Error = error }), (events.Count - 1, last with { Delta = "2" }),
        (events.Count - 1, last with { Revision = revision })
    };
    foreach (var (index, replacement) in changes)
    {
        var corrupted = events.ToArray();
        corrupted[index] = replacement;
        Require(!MatchesStream(corrupted, task, revision, ids), $"accepted corrupted event at index {index}");
    }
    Console.WriteLine($"PASS complete event stream and {changes.Length} rejected event mutations");
}
