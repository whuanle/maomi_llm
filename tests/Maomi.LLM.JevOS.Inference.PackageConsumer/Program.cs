using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
#if JEVOS_Q4
using Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;
const string checkpoint = "G:/models/maomi-bench/jevos-v4/jevos-v4-q4_k_m.gguf";
const string referenceFile = "artifacts/jevos-reference/reference-q4.json";
#else
using Maomi.LLM.Runtime.Models.Jev.JevOS;
const string checkpoint = "G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf";
const string referenceFile = "artifacts/jevos-reference/reference.json";
#endif

// Intentionally package-only. This assembly has no ProjectReference or Core friend identity.
string modelPath = args.Length == 0 ? checkpoint : args[0];
var loader = new ModelLoader(JevOsRuntime.CreateEngineOptions(), adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
using var scheduler = loader.CpuScheduler;
using var reference = JsonDocument.Parse(File.ReadAllBytes(args.Length > 1 ? args[1] : referenceFile));
if (reference.RootElement.GetProperty("modelSha256").GetString() != JevOsRuntime.ModelSha256)
    throw new InvalidDataException("Reference and package target different checkpoints.");
JsonElement row = reference.RootElement.GetProperty("cases")[0];
string prompt = row.GetProperty("prompt").GetString()!;
using (var model = loader.Load(modelPath))
{
    await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxSessions = 2, MaxQueuedTasks = 2 });
    await using var session = model.CreateJevOsInferenceSession(runtime);
    var tokenizer = await session.Submit(JevOsRequest.TokenizePrompt(prompt)).Completion;
    if (tokenizer.Status != InferenceTaskStatus.Completed || !tokenizer.Output!.Tokens!.SequenceEqual(row.GetProperty("tokens").EnumerateArray().Select(x => x.GetInt32())))
        throw new InvalidDataException("Packaged tokenizer differs from independent reference.");
    var task = session.Submit(JevOsRequest.RunTokens(tokenizer.Output!.Tokens!.ToArray(), true), new() { RequestId = "packaged-probe", Timeout = TimeSpan.FromMinutes(2) });
    var result = await task.Completion;
    if (result.Status != InferenceTaskStatus.Completed) throw new InvalidDataException(result.Error?.Message);
    var actual = result.Output!.Binary!;
    float[] logits = row.GetProperty("logits").EnumerateArray().Select(x => x.GetSingle()).ToArray();
    if (Math.Abs(actual.NoLogit - logits[0]) > .01 || Math.Abs(actual.YesLogit - logits[1]) > .01 || Math.Abs(actual.YesProbability - row.GetProperty("yesProbability").GetDouble()) > .002)
        throw new InvalidDataException("Packaged binary forward differs from independent reference.");
    using var facade = model.CreateJevOsSession(runtime);
    bool nestedRefused = false;
    scheduler.Execute(_ => { try { facade.RunTokens([0]); } catch (InvalidOperationException) { nestedRefused = true; } });
    if (!nestedRefused || facade.InferenceSession.Snapshot.Busy || loader.Budget.ActiveSessions != 2 || session.Snapshot.CachedTokenCount != 0)
        throw new InvalidDataException("Packaged Core binding/ownership failure.");
    Console.WriteLine($"PACKAGE probe PASS; TaskId={task.TaskId.Value}; tokens={actual.PromptTokens}; logits={actual.NoLogit:R}/{actual.YesLogit:R}; P={actual.YesProbability:R}; ISA={model.Kernels.Mode}/FMA={model.Kernels.UsesFma}");
}
if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || scheduler.ActiveCompute != 0 || scheduler.QueuedOperations != 0)
    throw new InvalidDataException("Package consumer leaked resources.");
Console.WriteLine($"PACKAGE PASS; four counters zero; DynamicCode={System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported}");
