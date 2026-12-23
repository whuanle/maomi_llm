using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Jev.JevOS.Q4;

namespace Maomi.LLM.JevOS.Tests;

internal static class Int8Tests
{
    private static readonly (string Evidence, string Question)[] Inputs =
    [
        ("Hello.", "Is this a greeting?"),
        ("包裹已于昨天签收。", "快递目前还在运输中吗？"),
        (string.Concat(Enumerable.Repeat(" Rain is expected tomorrow.", 19)), "Is rain forecast?")
    ];

    internal static void Run(Dictionary<string, string> options)
    {
        string path = options.GetValueOrDefault("--model", "G:/models/maomi-bench/jevos-v4/jevos-v4-q4_k_m.gguf");
        using (var file = File.OpenRead(path))
            Check(Convert.ToHexStringLower(SHA256.HashData(file)) == JevOsRuntime.ModelSha256, "Q4_K_M checkpoint SHA");
        if (options.ContainsKey("--json") && !options.ContainsKey("--reference"))
            throw new ArgumentException("INT8 --json requires --reference.");

        var defaults = JevOsRuntime.CreateEngineOptions();
        RejectUnavailable(path, defaults with { CpuKernels = new() { Mode = CpuKernelMode.Scalar } });
        RejectUnavailable(path, defaults with { CpuKernels = new() { Fma = FmaMode.Disabled } });
        if (!AvxVnni.IsSupported || !Fma.IsSupported || !Avx2.IsSupported)
        {
            RejectUnavailable(path, defaults);
            try
            {
                using var unexpected = JevOsRuntime.LoadWithInt8Activations(path);
                throw new InvalidDataException("INT8 facade silently accepted unsupported hardware.");
            }
            catch (PlatformNotSupportedException) { }
            Console.WriteLine("PASS unsupported INT8 hardware rejected by load, session and inference APIs.");
            return;
        }

        JevOsResult[] expected;
        using (var handle = JevOsRuntime.LoadWithInt8Activations(path))
        {
            expected = Inputs.Select(row => handle.Run(row.Evidence, row.Question)).ToArray();
            Check(expected[0].Answer && expected[0].YesProbability > .9, "Greeting classification");
            Check(expected[2].PromptTokens > 64, "Long attention fixture");
        }
        var ordinary = new JevOsResult[Inputs.Length];
        using (var handle = JevOsRuntime.Load(path))
            for (int i = 0; i < Inputs.Length; i++)
                ordinary[i] = handle.Run(Inputs[i].Evidence, Inputs[i].Question);
        Check(!ordinary.SequenceEqual(expected), "Expected INT8 numerical path to differ from ordinary Q4.");

        foreach (int threads in new[] { 1, 4 })
        {
            var loader = new ModelLoader(defaults with { MaxCpuConcurrency = threads }, adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
            using var scheduler = loader.CpuScheduler;
            using (var model = loader.Load(path))
            {
                using var int8 = model.CreateJevOsInt8Session();
                using var normal = model.CreateJevOsSession();
                // Initialize the shared model in both orders and check against separate loads.
                if (threads == 1) CheckResults(normal, ordinary);
                CheckResults(int8, expected);
                CheckResults(normal, ordinary);
                CheckResults(int8, expected);
                Check(int8.RunBatch([Inputs[2], Inputs[0], Inputs[1]]).SequenceEqual(
                    new[] { expected[2], expected[0], expected[1] }), "Packed and individual INT8 results differ.");
                if (threads == 4)
                {
                    CheckMixedSessions(model, expected[1], ordinary[1]).GetAwaiter().GetResult();
                    CheckReplay(int8, normal, expected);
                    CheckPrefix(int8);
                    CheckCancellation(int8, expected[0]);
                    CheckResults(normal, ordinary);
                    if (options.TryGetValue("--reference", out string? reference))
                        Compare(reference, options.GetValueOrDefault("--json"), JevOsRuntime.ModelSha256,
                            prompt => int8.TokenizePrompt(prompt), prompt =>
                            {
                                var value = int8.RunPrompt(prompt);
                                return new(value.NoLogit, value.YesLogit, value.YesProbability, value.PromptTokens);
                            });
                }
                Check(!int8.InferenceSession.Snapshot.Busy && int8.InferenceSession.Snapshot.CachedTokenCount == 0,
                    "INT8 inference state after completion");
                Check(scheduler.HighWaterCompute > (threads == 1 ? 0 : 1) && scheduler.HighWaterCompute <= threads,
                    "INT8 parallelism outside configured budget");
            }
            Released(loader);
        }
        Console.WriteLine("PASS INT8 Q4_K_M load, 1/4 worker parity, header isolation, batch, prefix, cancellation and resources.");
    }

    private static void RejectUnavailable(string path, EngineOptions options)
    {
        var loader = new ModelLoader(options, adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
        using var scheduler = loader.CpuScheduler;
        using (var model = loader.Load(path))
        {
            try
            {
                using var unexpected = model.CreateJevOsInt8Session();
                throw new InvalidDataException("Unsupported INT8 session accepted.");
            }
            catch (PlatformNotSupportedException) { }
            RejectInferenceSession(model).GetAwaiter().GetResult();
            Check(loader.Budget.ActiveSessions == 0 && loader.Budget.ReservedBytes == model.ControlledBytes,
                "Failed INT8 session left resources reserved.");
        }
        Released(loader);
    }

    private static async Task RejectInferenceSession(LoadedModel model)
    {
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxSessions = 1 });
        try
        {
            await using var unexpected = model.CreateJevOsInt8InferenceSession(runtime);
            throw new InvalidDataException("Unsupported INT8 inference session accepted.");
        }
        catch (PlatformNotSupportedException) { }
    }

    private static async Task CheckMixedSessions(LoadedModel model, JevOsResult expectedInt8, JevOsResult expectedNormal)
    {
        await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 2, MaxSessions = 2 });
        await using var int8 = model.CreateJevOsInt8InferenceSession(runtime);
        await using var normal = model.CreateJevOsInferenceSession(runtime);
        var row = Inputs[1];
        var first = int8.Submit(JevOsRequest.Run(row.Evidence, row.Question));
        var second = normal.Submit(JevOsRequest.Run(row.Evidence, row.Question));
        var results = await Task.WhenAll(first.Completion, second.Completion).WaitAsync(TimeSpan.FromSeconds(30));
        Check(results[0].Output?.Binary == expectedInt8 && results[1].Output?.Binary == expectedNormal,
            "Concurrent INT8 and ordinary inference sessions changed results.");
    }

    private static void CheckResults(JevOsSession session, JevOsResult[] expected)
    {
        for (int i = 0; i < Inputs.Length; i++)
        {
            var row = Inputs[i];
            Check(session.Run(row.Evidence, row.Question) == expected[i], $"Unexpected result for fixture {i}");
        }
    }

    private static void CheckReplay(JevOsSession int8, JevOsSession normal, JevOsResult[] expected)
    {
        // This independent reference case crosses 0.5 without the FP32 replay.
        const string evidence = "I feel slightly frustrated.";
        const string question = "How angry is the customer?\nScale from lowest to highest: calm < annoyed < angry < furious"
            + "\nIs the answer at the following level or higher?\nLevel: annoyed";
        var reference = normal.Run(evidence, question);
        Check(reference.YesProbability is > 0.5 and < 0.525, "Decision boundary fixture");
        Check(int8.Run(evidence, question) == reference, "Uncertain INT8 prediction was not recomputed.");
        var batch = int8.RunBatch([Inputs[0], (evidence, question), Inputs[2]]);
        Check(batch[0] == expected[0] && batch[1] == reference && batch[2] == expected[2],
            "Replaying a single batch item affected another result.");
    }

    private static void CheckPrefix(JevOsSession session)
    {
        const string evidence = "The courier has not delivered the package.", instruction = "Classify.";
        string[] choices = ["billing", "shipping" + string.Concat(Enumerable.Repeat(" or delivery", 38)), "其他"];
        string question = instruction + "\nCandidates:" + string.Concat(choices.Select(x => "\n- " + x))
            + "\nAmong the candidates, is it this one?\nCandidate: ";
        var answers = choices.Select(x => session.Run(evidence, question + x)).ToArray();
        Check(answers[1].PromptTokens - answers[2].PromptTokens >= 64, "Long suffix fixture");
        var expected = JevOsChoiceResult.FromBinaryProbabilities(answers.Select(r => r.YesProbability).ToArray());
        var actual = session.Choose(evidence, instruction, choices);
        Check(actual.Probabilities.SequenceEqual(expected.Probabilities) && actual.BestIndex == expected.BestIndex,
            "INT8 prefix changed candidate probabilities.");
        var tie = session.Choose(evidence, instruction, ["same", "same "]);
        Check(tie.BestIndex == 0 && tie.Probabilities.SequenceEqual(new[] { .5, .5 }), "Single-token suffix");
    }

    private static void CheckCancellation(JevOsSession session, JevOsResult expected)
    {
        var before = session.InferenceSession.Snapshot.Revision;
        var task = session.Submit(JevOsRequest.RunTokens(new int[512]));
        Check(SpinWait.SpinUntil(() => task.Snapshot.Status == InferenceTaskStatus.Running, TimeSpan.FromSeconds(5)),
            "INT8 task did not start.");
        task.Cancel();
        Check(task.Completion.WaitAsync(TimeSpan.FromSeconds(30)).GetAwaiter().GetResult().Status == InferenceTaskStatus.Cancelled,
            "Running INT8 task ignored cancellation.");
        Check(!session.InferenceSession.Snapshot.Busy && session.InferenceSession.Snapshot.Revision == before,
            "Cancelled INT8 request committed state.");
        Check(session.Run(Inputs[0].Evidence, Inputs[0].Question) == expected, "Reuse after cancellation");
    }

    internal readonly record struct Prediction(float NoLogit, float YesLogit, double YesProbability, int PromptTokens);

    internal static void Compare(string reference, string? output, string sha256,
        Func<string, int[]> tokenize, Func<string, Prediction> run)
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(reference));
        Check(document.RootElement.GetProperty("modelSha256").GetString() == sha256,
            "Wrong reference checkpoint");
        var results = new List<Int8Comparison>();
        foreach (var row in document.RootElement.GetProperty("cases").EnumerateArray())
        {
            string prompt = row.GetProperty("prompt").GetString()!;
            string id = row.GetProperty("id").GetString()!;
            var ids = row.GetProperty("tokens").EnumerateArray().Select(v => v.GetInt32()).ToArray();
            Check(tokenize(prompt).SequenceEqual(ids), $"INT8 input tokens differ for {id}");
            var actual = run(prompt);
            var logits = row.GetProperty("logits");
            double error = Math.Max(Math.Abs(actual.NoLogit - logits[0].GetDouble()), Math.Abs(actual.YesLogit - logits[1].GetDouble()));
            double expected = row.GetProperty("yesProbability").GetDouble();
            Check(double.IsFinite(error) && actual.YesProbability is >= 0 and <= 1 && actual.PromptTokens == ids.Length,
                $"Invalid INT8 result for {id}");
            results.Add(new(id, actual.NoLogit, actual.YesLogit, actual.YesProbability, expected, error,
                Math.Abs(actual.YesProbability - expected), (actual.YesProbability >= .5) != (expected >= .5)));
        }
        Check(results.Count > 0, "Empty INT8 reference");
        Console.WriteLine($"INT8 reference {results.Count} cases, maxLogit={results.Max(r => r.MaxLogitError):G7}, " +
            $"maxP={results.Max(r => r.ProbabilityError):G7}, meanP={results.Average(r => r.ProbabilityError):G7}, " +
            $"flips={results.Count(r => r.Flipped)}");
        if (output != null)
            File.WriteAllText(output, JsonSerializer.Serialize(results.ToArray(), Int8JsonContext.Default.Int8ComparisonArray));
    }

    private static void Released(ModelLoader loader)
    {
        Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 &&
            loader.CpuScheduler.ActiveCompute == 0 && loader.CpuScheduler.QueuedOperations == 0, "INT8 resource leak");
    }

    private static void Check(bool value, string message)
    {
        if (!value) throw new InvalidDataException(message);
    }
}

internal sealed record Int8Comparison(string Id, float NoLogit, float YesLogit, double YesProbability, double ReferenceProbability,
    double MaxLogitError, double ProbabilityError, bool Flipped);

[JsonSerializable(typeof(Int8Comparison[]))]
[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
internal partial class Int8JsonContext : JsonSerializerContext;
