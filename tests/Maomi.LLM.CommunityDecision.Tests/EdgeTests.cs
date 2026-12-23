using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;

internal static partial class Program
{
    private static void WattEdges()
    {
        var loader = new ModelLoader(WattFlashRuntime.CreateEngineOptions(), adapters: new ModelAdapterRegistry(WattFlashRuntime.Adapter));
        using var cpu = loader.CpuScheduler;
        using (var model = loader.Load(ModelPath("watt-flash-0.1")))
        using (var session = model.CreateWattFlashSession())
        using (var reference = JsonDocument.Parse(File.ReadAllBytes(Evidence + "/watt-edge-reference.json")))
        {
            // LF, Metaspace and the digit occupy three IDs per two UTF-8 bytes.
            // Exercise a fresh arena before the overflow case requests all 8192 rows.
            string lines = string.Concat(Enumerable.Repeat("\n1", 128));
            var multiline = session.Choose(lines, "1", [new("y"), new("n")]);
            Check(multiline.ComputedTokens == 128 * 3 + 12, "Watt reserves all packed rows after line feeds");
            // Each " a" is a single token in the frozen BPE. BOS and EOS fill the last two slots.
            string full = string.Concat(Enumerable.Repeat(" a", 8190));
            var rejected = session.Submit(DecisionWork.Run(DecisionRequest.Noul(full, "Check."))).Completion.GetAwaiter().GetResult();
            Check(rejected.Status == InferenceTaskStatus.Failed && rejected.Error?.Code == EngineError.InputLimitExceeded &&
                !session.Session.Snapshot.Busy && rejected.Output is null, "Question cannot exceed a full state, writer released");
            Check(session.Tokenize(" a", false).SequenceEqual([476]), "Packed overflow recovers on the same session");
            foreach (var row in reference.RootElement.GetProperty("cases").EnumerateArray())
            {
                var request = ParseRequest(row.GetProperty("request"), true);
                var done = session.Submit(DecisionWork.Run(request)).Completion.GetAwaiter().GetResult();
                Check(done.Status == InferenceTaskStatus.Completed, "Watt edge completes: " + done.Error?.Message);
                var output = done.Output!;
                Check(output.Layout!.Ids.SequenceEqual(row.GetProperty("ids").EnumerateArray().Select(x => x.GetInt32())), "Edge independently packed IDs");
                Check(output.Layout.Positions.SequenceEqual(row.GetProperty("positions").EnumerateArray().Select(x => x.GetInt32())), "Edge independent positions");
                Check(output.Layout.Segments.SequenceEqual(row.GetProperty("segments").EnumerateArray().Select(x => x.GetInt32())), "Edge independent segments");
                Check(output.Layout.Ids.Count(x => x == 4) == 2 && output.Layout.Markers[0].SequenceEqual(row.GetProperty("markers")[0].EnumerateArray().Select(x => x.GetInt32())), "Literal mask cannot forge owned markers");
                Check(output.TruncatedFields!.SequenceEqual(row.GetProperty("truncated").EnumerateArray().Select(x => x.GetString()!)), "Exact native per-field truncation report");
                var actual = output.Result!.Answers[0];
                double logitError = actual.Logits.Zip(row.GetProperty("logits").EnumerateArray().Select(x => x.GetSingle()), (a,b) => Math.Abs(a-b)).Max();
                double pError = actual.Probabilities.Zip(row.GetProperty("probabilities").EnumerateArray().Select(x => x.GetDouble()), (a,b) => Math.Abs(a-b)).Max();
                Check(logitError <= .01 && pError <= .002, "Unchanged independent edge numeric gates");
                var reused = session.Noul("Hello.", "Is this a greeting?");
                Check(output.Layout.Ids.SequenceEqual(row.GetProperty("ids").EnumerateArray().Select(x => x.GetInt32())) && reused.Answers.Count == 1, "Edge snapshot survives real session reuse");
                Console.WriteLine($"EDGE {row.GetProperty("id").GetString()}: tokens={output.Layout.Ids.Count}, logitError={logitError:R}, pError={pError:R}");
            }
        }
        Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && cpu.ActiveCompute == 0 && cpu.QueuedOperations == 0, "Edge final four counters zero");
    }
}
