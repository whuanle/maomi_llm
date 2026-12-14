using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;

internal static partial class Program
{
    private static void NativeFacades()
    {
        foreach (string name in new[] { "verdict-small", "watt-flash-0.1" })
        foreach (bool native in new[] { false, true })
        {
            var options = name == "verdict-small" ? VerdictSmallRuntime.CreateEngineOptions() : WattFlashRuntime.CreateEngineOptions();
            var loader = new ModelLoader(options, adapters: new ModelAdapterRegistry(Adapter(name)));
            using var cpu = loader.CpuScheduler;
            using (var model = loader.Load(native ? $"G:/models/maomi-bench/{name}/model.safetensors" : ModelPath(name)))
            using (var session = new DecisionSession(model, Adapter(name), NativeProgram(name, model)))
            using (var reference = JsonDocument.Parse(File.ReadAllBytes($"{Evidence}/{name}-reference.json")))
            {
                foreach (string kind in new[] { "choice", "score" })
                {
                    var row = reference.RootElement.GetProperty("cases").EnumerateArray().First(x => x.GetProperty("request").GetProperty("questions").EnumerateObject().First().Value.GetProperty("type").GetString() == kind);
                    var request = ParseRequest(row.GetProperty("request"), false); var q = request.Questions[0];
                    // Invoke the actual named public facade, rather than a probability factory or direct program.
                    var result = kind == "choice" ? session.Choose(request.State, q.Instructions, q.Options)
                        : session.Score(request.State, q.Instructions, q.Options.Select(o => o.Description!).ToArray());
                    var gold = row.GetProperty("answers")[0].GetProperty("probabilities").EnumerateArray().Select(x => x.GetDouble()).ToArray();
                    var answer = result.Answers[0];
                    Check(answer.Kind == q.Kind && answer.Id == "answer" && answer.Probabilities.Count == gold.Length, "Actual named facade result kind/ownership");
                    Check(answer.Probabilities.Zip(gold, (a,b) => Math.Abs(a-b)).Max() <= .002 && answer.BestIndex == Array.IndexOf(gold, gold.Max()), "Actual Choose/Score independent probabilities and argmax");
                    if (kind == "score") Check(Math.Abs(answer.ExpectedLevel!.Value - gold.Select((p,i) => p*i).Sum()) <= .002 * gold.Length * gold.Length, "Actual Score independent expected level");
                    Console.WriteLine($"FACADE {name}/{kind} native={native} independent reference PASS");
                }
            }
            Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && cpu.ActiveCompute == 0 && cpu.QueuedOperations == 0, "Named facade final four counters zero");
        }
    }
}
