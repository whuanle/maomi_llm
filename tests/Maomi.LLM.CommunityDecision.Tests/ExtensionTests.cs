using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;

internal static partial class Program
{
    private static string ExtensionReference => Environment.GetEnvironmentVariable("MAOMI_DECISION_REFERENCE") ??
        "artifacts/community-decision-integration/20261209-01a259a1/reference-v4";
    private static void Extensions()
    {
        foreach (bool native in new[] { false, true })
        {
            VerdictExtensions(native);
            WattExtensions(native);
        }
    }
    private static void VerdictExtensions(bool native)
    {
        var loader = new ModelLoader(VerdictSmallRuntime.CreateEngineOptions(), adapters: new ModelAdapterRegistry(VerdictSmallRuntime.Adapter));
        using var cpu = loader.CpuScheduler;
        using (var model = loader.Load(native ? "G:/models/maomi-bench/verdict-small/model.safetensors" : ModelPath("verdict-small")))
        using (var session = model.CreateVerdictSmallSession())
        using (var reference = JsonDocument.Parse(File.ReadAllBytes(ExtensionReference + "/verdict-extension.json")))
        {
            foreach (var row in reference.RootElement.GetProperty("cases").EnumerateArray())
            {
                string rendered = VerdictSmallState.Render(row.GetProperty("state"));
                Check(rendered == row.GetProperty("rendered").GetString(), "Pinned arbitrary JSON state serialization");
                var request = new DecisionRequest(rendered, [DecisionQuestion.Choose("answer", "Classify.", [new("billing", "Payments and refunds"), new("technical", "Errors and outages")])], true);
                var result = session.Submit(DecisionWork.Run(request)).Completion.GetAwaiter().GetResult();
                Check(result.Status == InferenceTaskStatus.Completed, "Verdict chunks complete: " + result.Error?.Message);
                var output = result.Output!; var chunks = row.GetProperty("ids").EnumerateArray().ToArray();
                Check(output.Sequences!.Count == chunks.Length + 2, "Upstream chunk count + options");
                for (int i = 0; i < chunks.Length; i++) Check(output.Sequences[i].Ids.SequenceEqual(chunks[i].EnumerateArray().Select(x => x.GetInt32())), "Decode/re-encode overlapping chunk IDs");
                double hidden = 0;
                CompareVector(row.GetProperty("aggregate").EnumerateArray().Select(x => x.GetSingle()).ToArray(), output.Result!.Diagnostics!["state-aggregate"], .003, ref hidden, "Upstream chunk aggregation");
                CheckAnswer(output.Result.Answers[0], row);
                Console.WriteLine($"VERDICT EXT native={native} {row.GetProperty("id").GetString()}: chunks={chunks.Length}, hiddenError={hidden:R}");
            }
            LowBudget(model, VerdictSmallRuntime.Adapter, new VerdictSmallProgram(model.Kernels));
        }
        Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && cpu.ActiveCompute == 0 && cpu.QueuedOperations == 0, "Verdict extension final resource zero");
    }
    private static void WattExtensions(bool native)
    {
        var loader = new ModelLoader(WattFlashRuntime.CreateEngineOptions(), adapters: new ModelAdapterRegistry(WattFlashRuntime.Adapter));
        using var cpu = loader.CpuScheduler;
        using (var model = loader.Load(native ? "G:/models/maomi-bench/watt-flash-0.1/model.safetensors" : ModelPath("watt-flash-0.1")))
        using (var session = model.CreateWattFlashSession())
        using (var reference = JsonDocument.Parse(File.ReadAllBytes(ExtensionReference + "/watt-extension.json")))
        {
            Check(model.Descriptor.EstimatedSessionWorkspaceBytes == (ulong)CpuDecisionBuffers.EncoderBytesFor(8192) + 32UL*1024*1024,
                "Inspector reports the true maximum context scratch/state envelope");
            foreach (var row in reference.RootElement.GetProperty("cases").EnumerateArray())
            {
                var request = ParseRequest(row.GetProperty("request"), true);
                int workspace = new WattFlashProgram(model.Kernels).GetWorkspaceBytes(DecisionWork.Run(request));
                long allocation = GC.GetTotalAllocatedBytes(true), stamp = Stopwatch.GetTimestamp();
                var task = session.Submit(DecisionWork.Run(request), new() { RequestId = row.GetProperty("id").GetString(), Timeout = TimeSpan.FromMinutes(20) });
                var result = task.Completion.GetAwaiter().GetResult();
                double elapsed = Stopwatch.GetElapsedTime(stamp).TotalMilliseconds;
                long allocated = GC.GetTotalAllocatedBytes(true) - allocation;
                Check(result.Status == InferenceTaskStatus.Completed, "Watt extended completes: " + result.Error?.Message);
                var value = result.Output!;
                Check(value.Layout!.Ids.SequenceEqual(row.GetProperty("ids").EnumerateArray().Select(x => x.GetInt32())), "Long exact IDs");
                Check(value.Layout.Positions.SequenceEqual(row.GetProperty("positions").EnumerateArray().Select(x => x.GetInt32())), "Long reset positions");
                Check(value.Layout.Segments.SequenceEqual(row.GetProperty("segments").EnumerateArray().Select(x => x.GetInt32())), "Long question segments");
                var markers = row.GetProperty("markers").EnumerateArray().ToArray();
                for (int i = 0; i < markers.Length; i++) Check(value.Layout.Markers[i].SequenceEqual(markers[i].EnumerateArray().Select(x => x.GetInt32())), "Long markers");
                var answers = row.GetProperty("answers").EnumerateArray().ToArray();
                for (int i = 0; i < answers.Length; i++) CheckAnswer(value.Result!.Answers[i], answers[i]);
                Check(task.Snapshot.RequestId == row.GetProperty("id").GetString() && task.Snapshot.SessionId == session.Session.SessionId, "Long result attribution");
                var logits = value.Result!.Answers.SelectMany(answer => answer.Logits).ToArray();
                string digest = Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(
                    System.Runtime.InteropServices.MemoryMarshal.AsBytes(logits.AsSpan())));
                Console.WriteLine(FormattableString.Invariant($"WATT EXT native={native} {row.GetProperty("id").GetString()}: tokens={value.Layout.Ids.Count}, workspace={workspace}, ms={elapsed:F2}, allocated={allocated}, controlled={loader.Budget.ReservedBytes}, RSS={Environment.WorkingSet}, logits={digest}"));
            }
            var overflow = session.Submit(DecisionWork.Run(DecisionRequest.Noul(new string('中', 8192), "Check."))).Completion.GetAwaiter().GetResult();
            Check(overflow.Status == InferenceTaskStatus.Failed && overflow.Error?.Code == EngineError.InputLimitExceeded && !session.Session.Snapshot.Busy, "8192 total request bound refuses oversized state+question");
            Check(session.Tokenize("Hello.").Length > 0, "Long overflow recovers");
            LowBudget(model, WattFlashRuntime.Adapter, new WattFlashProgram(model.Kernels));
        }
        Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && cpu.ActiveCompute == 0 && cpu.QueuedOperations == 0, "Watt extension final resource zero");
    }
    private static void CheckAnswer(DecisionAnswer answer, JsonElement expected)
    {
        double logit = answer.Logits.Zip(expected.GetProperty("logits").EnumerateArray().Select(x => x.GetSingle()), (a,b) => Math.Abs(a-b)).Max();
        double[] ps = expected.GetProperty("probabilities").EnumerateArray().Select(x => x.GetDouble()).ToArray();
        double probability = answer.Probabilities.Zip(ps, (a,b) => Math.Abs(a-b)).Max();
        Check(logit <= .01 && probability <= .002 && answer.BestIndex == Array.IndexOf(ps, ps.Max()), $"Unchanged extension logit/P/argmax gates: {logit:R}/{probability:R}");
    }
    private static void LowBudget(LoadedModel model, ModelAdapter adapter, InferenceProgram<DecisionWork, DecisionOutput> program)
    {
        var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxSessions = 1, MaxWorkspaceBytes = 0, MaxOperationStateBytes = 2 * 1024 * 1024, MaxTerminalRecords = 0 });
        try
        {
            var session = runtime.CreateSession(model, adapter, program);
            Check(session.Submit(DecisionWork.Tokenize("Hello.")).Completion.GetAwaiter().GetResult().Status == InferenceTaskStatus.Completed, "Zero-workspace Tokenize succeeds");
            Refused(() => session.Submit(DecisionWork.Tokenize(new string('a',32768))), EngineError.BudgetExceeded);
            Refused(() => session.Submit(DecisionWork.Run(DecisionRequest.Noul("Hello.", "Greeting?"))), EngineError.BudgetExceeded);
            Check(!session.Snapshot.Busy && session.Submit(DecisionWork.Tokenize("Recovery.")).Completion.GetAwaiter().GetResult().Status == InferenceTaskStatus.Completed, "Forward actual declaration refusal and tokenizer recovery");
        }
        finally { runtime.DisposeAsync().AsTask().GetAwaiter().GetResult(); }
    }
}
