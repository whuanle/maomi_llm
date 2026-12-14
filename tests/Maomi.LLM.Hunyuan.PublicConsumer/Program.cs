using System.Collections;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;

if (args.Length != 2) throw new ArgumentException("Supply export and immutable reference directories.");
Console.OutputEncoding = System.Text.Encoding.UTF8;
const string digest = "487d821908d88bb41a4c940cd4695b791ecd92430b0600a1a3a0dcf321266cbb";
Require(Hash(Path.Combine(args[1], "index.json")) == "61392f8783cd0f464f0be5cadc8da3f750108b41887c2b7c63bfabae734fbec5", "frozen index");
using var index = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(args[1], "index.json")));
Require(Hash(Path.Combine(args[1], "predictions.json")) == index.RootElement.GetProperty("payloads").GetProperty("predictions.json").GetProperty("sha256").GetString(), "frozen predictions");
using var predictions = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(args[1], "predictions.json")));
var expected = predictions.RootElement.GetProperty("translations")[0];
int[] ids = Ids(expected, "tokenIds"), generated = Ids(expected, "generatedTokenIds");
Console.WriteLine($"DynamicCode={RuntimeFeature.IsDynamicCodeSupported} architecture={RuntimeInformation.ProcessArchitecture} runtime={RuntimeInformation.FrameworkDescription}");
var loader = new ModelLoader(new() { MaxControlledBytes = 6L << 30, ExpectedModelSha256 = digest }, adapters: new ModelAdapterRegistry(HunyuanTranslationRuntime.Adapter));
HunyuanTranslationResult retained;
using (var model = loader.Load(Path.Combine(args[0], "model.safetensors")))
{
    Console.WriteLine($"modelSha256={digest} kernels={model.Kernels.Mode} FMA={model.Kernels.UsesFma}");
    using (var single = model.CreateHunyuanTranslationSession(new() { MaxNewTokens = 1 }))
    {
        var one = single.Run(new("Hello, world!"));
        Require(one.GeneratedTokenIds.SequenceEqual(new[] { 120020 }) && one.ForcedEos && one.ReachedTokenLimit && one.GeneratedTokenCount == 1 && one.CacheCount == 28 && single.Snapshot.CachedTokenCount == 28, "max1 actual output/cache");
    }
    await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxQueuedTasks = 1 });
    await using var session = runtime.CreateHunyuanTranslationSession(model, conversationId: "public-hunyuan");
    var invalid = await session.Submit(new("Hello", TargetLanguage: "invalid")).Completion;
    Require(invalid.Status == InferenceTaskStatus.Failed && invalid.Error?.Code == EngineError.UnsupportedProfile && invalid.Output is null && session.Snapshot.CachedTokenCount == 0 && !session.Snapshot.Busy, "invalid rollback");
    var before = session.Snapshot;
    var task = session.Submit(new(expected.GetProperty("source").GetString()!), new() { Streaming = true, ExpectedRevision = before.Revision, RequestId = "hello" });
    var events = new List<InferenceEvent>(); await foreach (var item in task.Events) events.Add(item);
    var done = await task.Completion; var snapshot = task.Snapshot;
    Require(done.Status == InferenceTaskStatus.Completed && done.Error is null && done.Output is not null, "completion"); retained = done.Output!;
    Require(MatchesResult(retained, expected), "complete frozen result");
    Require(snapshot.TaskId == task.TaskId && snapshot.ModelInstanceId == model.InstanceId && snapshot.SessionId == before.SessionId && snapshot.SequenceId != before.SequenceId && snapshot.ConversationId == "public-hunyuan" && snapshot.RequestId == "hello" && snapshot.Status == InferenceTaskStatus.Completed && snapshot.Error is null && snapshot.Revision == before.Revision + 2 && snapshot.Revision == session.Snapshot.Revision && session.Snapshot.CachedTokenCount == retained.CacheCount, "all public ownership/revision/cache");
    Require(MatchesStream(events, snapshot, before.Revision + 1, generated), "whole event stream");
    var first = events[0]; var last = events[^1]; var failure = new InferenceFailure(InferenceFailureReason.ProgramError, "control");
    var mutations = new (int At, InferenceEvent Item)[] {
        (0, first with { TaskId = new(Guid.Empty) }), (0, first with { SessionId = new(Guid.Empty) }), (0, first with { SequenceId = new(Guid.Empty) }),
        (0, first with { EventIndex = 99 }), (0, first with { Revision = snapshot.Revision }), (0, first with { Delta = "wrong" }),
        (0, first with { Status = InferenceTaskStatus.Failed }), (0, first with { Error = failure }),
        (0, first with { IsTerminal = true }), (0, first with { IsTerminal = true, Status = InferenceTaskStatus.Failed, Delta = null }),
        (events.Count-1, last with { IsTerminal = false }), (events.Count-1, last with { Status = InferenceTaskStatus.Failed }),
        (events.Count-1, last with { Error = failure }), (events.Count-1, last with { Delta = "120020" }), (events.Count-1, last with { Revision = before.Revision+1 }) };
    foreach (var mutation in mutations) { var bad = events.ToArray(); bad[mutation.At] = mutation.Item; Require(!MatchesStream(bad, snapshot, before.Revision + 1, generated), "rejected event mutation"); }
    Require(!MatchesStream(events.Skip(1).ToArray(), snapshot, before.Revision+1, generated), "reject truncated stream");
    Require(!task.Cancel(), "cancel after commit");
    Require(runtime.ActiveTaskCount == 0 && runtime.RetainedInputBytes == 0, "task/input ledgers");
    Console.WriteLine($"PASS {mutations.Length+1} adversarial stream controls; ids=[{string.Join(',',retained.TokenIds)}] generated=[{string.Join(',',retained.GeneratedTokenIds)}] text={retained.Text} input={retained.InputTokenCount} source={retained.SourceTokenCount} generatedCount={retained.GeneratedTokenCount} cache={retained.CacheCount} forced={retained.ForcedEos}");
    // Independent result checker must reject corrupted fixture values as well.
    Require(!MatchesResult(retained, predictions.RootElement.GetProperty("forcedEosLimitOne")), "wrong golden rejected");
}
foreach (object view in new object[] { retained.TokenIds, retained.GeneratedTokenIds }) Require(view is not int[] && view is not IList && view is not ICollection && view is not IList<int> && view is not ICollection<int> && view is not ReadOnlyMemory<int>, "public backing array escape");
int[] copy = retained.TokenIds.ToArray(); copy[0] = -1;
Require(retained.TokenIds.SequenceEqual(ids) && retained.GeneratedTokenIds.SequenceEqual(generated) && MatchesResult(retained, expected), "owned result after all disposal");
Require(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && loader.Budget.CpuScheduler.ActiveCompute == 0 && loader.Budget.CpuScheduler.QueuedOperations == 0, "final controlled ledgers zero");
loader.Budget.CpuScheduler.Dispose(); Console.WriteLine("PASS public consumer; final_reserved=0 final_sessions=0 final_active_cpu=0 final_queued_cpu=0");
return 0;

static string Hash(string path) { using var file = File.OpenRead(path); return Convert.ToHexStringLower(SHA256.HashData(file)); }
static int[] Ids(JsonElement row, string key) => row.GetProperty(key).EnumerateArray().Select(x => x.GetInt32()).ToArray();
static void Require(bool ok, string message) { if (!ok) throw new InvalidOperationException(message); }
static bool MatchesResult(HunyuanTranslationResult r, JsonElement e) => r.Text == e.GetProperty("output").GetString() && r.TokenIds.SequenceEqual(Ids(e,"tokenIds")) && r.GeneratedTokenIds.SequenceEqual(Ids(e,"generatedTokenIds")) && r.SourceTokenCount == e.GetProperty("sourceTokenCount").GetInt32() && r.InputTokenCount == e.GetProperty("inputCount").GetInt32() && r.GeneratedTokenCount == e.GetProperty("generatedCount").GetInt32() && r.CacheCount == e.GetProperty("cacheCount").GetInt32() && r.ForcedEos == e.GetProperty("forcedEosProcessorApplied").GetBoolean() && r.ReachedTokenLimit == r.ForcedEos;
static bool MatchesStream(IReadOnlyList<InferenceEvent> events, InferenceTaskSnapshot task, long revision, int[] generated)
{
    if (events.Count != generated.Length + 1) return false;
    for (int i=0;i<events.Count;i++)
    {
        var e=events[i]; bool terminal=i==events.Count-1;
        if (e.TaskId!=task.TaskId || e.SessionId!=task.SessionId || e.SequenceId!=task.SequenceId || e.EventIndex!=i || e.IsTerminal!=terminal || e.Error is not null) return false;
        if (terminal) { if(e.Status!=InferenceTaskStatus.Completed || e.Revision!=task.Revision || e.Delta is not null) return false; }
        else if(e.Status!=InferenceTaskStatus.Running || e.Revision!=revision || e.Delta!=generated[i].ToString(CultureInfo.InvariantCulture)) return false;
    }
    return true;
}
