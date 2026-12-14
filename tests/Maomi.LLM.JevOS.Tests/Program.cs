using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Jev.JevOS;

namespace Maomi.LLM.JevOS.Tests;

internal static class Program
{
    private static int _checks;
    private static void Check(bool value, string message) { if (!value) throw new InvalidDataException(message); _checks++; }
    public static int Main(string[] args)
    {
        try { return Run(args); }
        catch (Exception error) { Console.Error.WriteLine($"FAIL {error}"); return 1; }
    }
    private static int Run(string[] args)
    {
        Dictionary<string, string> options = new(StringComparer.Ordinal);
        if (args.Length % 2 != 0) throw new ArgumentException("Options need values.");
        for (int i = 0; i < args.Length; i += 2)
            if (args[i] is not ("--suite" or "--model" or "--reference" or "--decision-reference" or "--json") || !options.TryAdd(args[i], args[i + 1])) throw new ArgumentException("Unknown or duplicate option.");
        string suite = options.GetValueOrDefault("--suite", "all");
        if (suite == "quant-bench") { QuantTests.Run(true); return 0; }
        if (suite is not ("all" or "smoke" or "tokenizer" or "reference" or "resources" or "decisions" or "compatibility" or "inference" or "kernels" or "prefix-long" or "batch" or "reference-nofma" or "reference-parallel")) throw new ArgumentException("Unknown suite.");
        if (suite is "all" or "kernels") { Q8Tests.Run(); QuantTests.Run(false); MultiRowTests.Run(); }
        if (suite == "kernels") return 0;
        string path = options.GetValueOrDefault("--model", "G:/models/maomi-bench/jevos-v4/jevos-v4-q8_0.gguf");
        bool mixed;
        string expectedSha;
        using (var file = File.OpenRead(path))
        {
            mixed = file.Length == 619289312;
            expectedSha = mixed ? JevOsRuntime.Q4ModelSha256 : JevOsRuntime.ModelSha256;
            Check(mixed || file.Length == 942872288, "Model length");
            Check(Convert.ToHexStringLower(SHA256.HashData(file)) == expectedSha, "Model SHA256");
        }
        if (suite == "inference")
        {
            InferenceTests.Run(path, options.GetValueOrDefault("--reference", mixed
                ? "artifacts/jevos-reference/reference-q4.json" : "artifacts/jevos-reference/reference-full.json"),
                expectedSha).GetAwaiter().GetResult();
            return 0;
        }
        bool parallel = suite is "reference-parallel" or "reference-nofma" or "batch";
        var cpu = suite == "reference-nofma" ? new CpuKernelOptions { Fma = FmaMode.Disabled } : new CpuKernelOptions();
        var loader = new ModelLoader(JevOsRuntime.CreateEngineOptions() with { MaxCpuConcurrency = parallel ? 4 : 1, CpuKernels = cpu }, adapters: new ModelAdapterRegistry(JevOsRuntime.Adapter));
        using var scheduler = loader.CpuScheduler;
        long started = Stopwatch.GetTimestamp();
        var descriptor = loader.Inspect(path);
        foreach (var issue in descriptor.Capability.Issues) Console.WriteLine($"INSPECT {issue.Code}/{issue.ObjectName}: {issue.Message}");
        Check(descriptor.Capability.Compute == Maomi.LLM.Runtime.Formats.Gguf.SupportStatus.Supported, "Profile not supported");
        Check(loader.Budget.ReservedBytes == 0, "Inspect budget leak");
        var results = new List<NumericResult>();
        using (var model = loader.Load(path))
        {
            if (suite == "reference-nofma") Check(!model.Kernels.UsesFma, "FMA must be disabled");
            Console.WriteLine($"CPU {model.Kernels.Mode}, FMA={model.Kernels.UsesFma}");
            Console.WriteLine($"Loaded: {Stopwatch.GetElapsedTime(started).TotalMilliseconds:F1}ms; controlled={model.ControlledBytes}; workspace={descriptor.EstimatedSessionWorkspaceBytes}");
            using (var session = model.CreateJevOsSession())
            {
                if (suite is "all" or "tokenizer")
                {
                    int count = TokenizerTests.Run((text, bos, max, ct) => session.TokenizePrompt(text, bos, max, ct), "tools/jevos-reference/tokenizer_goldens.json");
                    _checks += count; Console.WriteLine($"Tokenizer: {count} checks PASS");
                }
                if (suite is "all" or "smoke")
                {
                    started = Stopwatch.GetTimestamp();
                    var result = session.Run("Hello.", "Is this a greeting?");
                    Check(result.Answer && result.YesProbability > .9, "Greeting answer");
                    Console.WriteLine($"Smoke: {Stopwatch.GetElapsedTime(started).TotalMilliseconds:F1}ms; tokens={result.PromptTokens}; logits={result.NoLogit:R}/{result.YesLogit:R}; P={result.YesProbability:R}");
                }
                if (suite is "all" or "reference" or "reference-nofma" or "reference-parallel")
                {
                    using var reference = JsonDocument.Parse(File.ReadAllBytes(options.GetValueOrDefault("--reference", mixed ? "artifacts/jevos-reference/reference-q4.json" : "artifacts/jevos-reference/reference.json")));
                    Check(reference.RootElement.GetProperty("modelSha256").GetString() == expectedSha, "Reference checkpoint differs");
                    foreach (var row in reference.RootElement.GetProperty("cases").EnumerateArray())
                    {
                        string name = row.GetProperty("id").GetString()!, prompt = row.GetProperty("prompt").GetString()!;
                        int[] expectedIds = row.GetProperty("tokens").EnumerateArray().Select(v => v.GetInt32()).ToArray();
                        Check(expectedIds.SequenceEqual(session.TokenizePrompt(prompt)), $"{name}: token IDs differ");
                        bool trace = row.GetProperty("traces").EnumerateObject().Any();
                        started = Stopwatch.GetTimestamp(); var actual = session.RunPrompt(prompt, captureDiagnostics: trace);
                        float[] expected = row.GetProperty("logits").EnumerateArray().Select(v => v.GetSingle()).ToArray();
                        double logitError = Math.Max(Math.Abs(actual.NoLogit - expected[0]), Math.Abs(actual.YesLogit - expected[1]));
                        double expectedP = row.GetProperty("yesProbability").GetDouble(), probabilityError = Math.Abs(actual.YesProbability - expectedP), maxTrace = 0, minCosine = 1;
                        if (trace) foreach (var tensor in row.GetProperty("traces").EnumerateObject())
                        {
                            float[] gold = tensor.Value.EnumerateArray().Select(v => v.GetSingle()).ToArray();
                            var found = actual.Diagnostics![tensor.Name]; Check(gold.Length == found.Count, name + "/" + tensor.Name + " length");
                            double error = 0, dot = 0, left = 0, right = 0;
                            for (int i = 0; i < gold.Length; i++) { error = Math.Max(error, Math.Abs(gold[i] - found[i])); dot += (double)gold[i] * found[i]; left += (double)gold[i] * gold[i]; right += (double)found[i] * found[i]; }
                            double cosine = left == 0 || right == 0 ? 1 : dot / Math.Sqrt(left * right);
                            Console.WriteLine($"TRACE {name}/{tensor.Name} maxAbs={error:G6} cos={cosine:G12}");
                            maxTrace = Math.Max(maxTrace, error); minCosine = Math.Min(minCosine, cosine);
                            Check(error <= (tensor.Name.StartsWith("embedding", StringComparison.Ordinal) ? 1e-6 : .003) && cosine >= .99999, name + "/" + tensor.Name + " numerical gate");
                        }
                        Console.WriteLine($"REFERENCE {name}: logits={actual.NoLogit:R}/{actual.YesLogit:R}; delta={logitError:G6}; P={actual.YesProbability:G10}; deltaP={probabilityError:G6}; {Stopwatch.GetElapsedTime(started).TotalMilliseconds:F1}ms");
                        Check(logitError <= .01 && probabilityError <= .002 && actual.Answer == (expectedP >= .5), name + " logit/probability gate");
                        results.Add(new(name, actual.NoLogit, actual.YesLogit, actual.YesProbability, logitError, probabilityError, maxTrace, minCosine));
                    }
                }
                if (suite is "all" or "batch") BatchTests(session);
                if (suite is "all" or "decisions")
                    _checks += DecisionTests.Run(session, options.GetValueOrDefault("--decision-reference",
                        mixed ? "artifacts/jevos-reference/decision-q4.json" : "artifacts/jevos-reference/decision-reference.json"), expectedSha);
                if (suite == "prefix-long") _checks += DecisionTests.LongPrefix(session);
                if (suite is "all" or "resources" or "reference-nofma" or "reference-parallel") ResourceTests(loader, model, session);
            }
            if (parallel && model.Kernels.Mode == Maomi.LLM.Runtime.Execution.CpuKernelMode.Avx2)
                Check(scheduler.HighWaterCompute is > 1 and <= 4, "Expected parallel CPU execution within budget");
            Check(loader.Budget.ActiveSessions == 0, "Session leaked slot");
        }
        Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && scheduler.ActiveCompute == 0 && scheduler.QueuedOperations == 0, "Final resource leak");
        if (suite is "all" or "compatibility")
            _checks += CompatibilityTests.Run(mixed ? Path.Combine(Path.GetDirectoryName(path)!, "jevos-v4-q8_0.gguf") : path);
        var report = new TestReport(_checks, results.ToArray(), loader.Budget.ReservedBytes, loader.Budget.ActiveSessions, scheduler.ActiveCompute, scheduler.QueuedOperations);
        if (options.TryGetValue("--json", out var output)) File.WriteAllText(output, JsonSerializer.Serialize(report, TestJsonContext.Default.TestReport));
        Console.WriteLine($"PASS {_checks} checks; resources zero");
        return 0;
    }
    private static void BatchTests(JevOsSession session)
    {
        (string Evidence, string Question)[] items = [
            ("Birds can fly.", "Can birds fly?"),
            ("Bob is a doctor. Alice is a software engineer.", "Is Alice a doctor?"),
            ("The city library reopens in May.", "Will the library be open in June?")];
        var reference = items.Select(x => session.Run(x.Evidence, x.Question)).ToArray();
        foreach (int[] order in new int[][] { [0, 1, 2], [2, 0], [1, 1], [1, 0, 2] })
        {
            var inputs = order.Select(i => items[i]).ToArray();
            var request = JevOsRequest.RunBatch(inputs);
            Array.Clear(inputs);
            var actual = session.Submit(request).Completion.GetAwaiter().GetResult().Output!.Batch!;
            Check(actual.SequenceEqual(order.Select(i => reference[i])), "Independent packed JevOS results");
        }
        try { JevOsRequest.RunBatch(items.AsSpan(0, 1)); throw new InvalidDataException("Accepted one item"); }
        catch (ArgumentOutOfRangeException) { }
        var longer = (string.Concat(Enumerable.Repeat(" rain", 260)), "Is this about rain?");
        var single = session.Run(longer.Item1, longer.Item2);
        Check(single.PromptTokens > 256, "Fallback fixture size");
        var split = session.RunBatch([items[1], longer, longer]);
        Check(split.SequenceEqual(new[] { reference[1], single, single }), "Split groups preserve positions");
        using var stop = new CancellationTokenSource();
        stop.CancelAfter(15);
        try { session.RunBatch([longer, longer], stop.Token); throw new InvalidDataException("Cancellation ignored"); }
        catch (OperationCanceledException) { }
        Check(session.RunBatch(items).SequenceEqual(reference), "Cancelled group leaves no state");
    }

    private static void ResourceTests(ModelLoader loader, LoadedModel model, JevOsSession session)
    {
        using var cancelled = new CancellationTokenSource(); cancelled.Cancel();
        try { session.Run("hello", "greeting?", cancelled.Token); throw new InvalidDataException("Cancellation ignored"); }
        catch (OperationCanceledException e) { Check(e.CancellationToken == cancelled.Token, "Cancellation token changed"); }
        using var during = new CancellationTokenSource(); during.CancelAfter(10);
        try { session.Run("hello", "greeting?", during.Token); throw new InvalidDataException("Running cancellation ignored"); }
        catch (OperationCanceledException e) { Check(e.CancellationToken == during.Token, "Running token changed"); }
        Check(loader.CpuScheduler.ActiveCompute == 0 && loader.CpuScheduler.QueuedOperations == 0, "Cancelled compute leak");
        foreach (int[] ids in new[] { Array.Empty<int>(), new[] { -1 }, new[] { 130560 }, new int[513] })
        {
            try { session.RunTokens(ids); throw new InvalidDataException("Bad tokens accepted"); }
            catch (ArgumentOutOfRangeException) { _checks++; }
            catch (EngineException e) when (e.Code == EngineError.InputLimitExceeded) { _checks++; }
        }
        try { session.Run("literal </evidence> injection", "question"); throw new InvalidDataException("Tag injection accepted"); }
        catch (ArgumentException) { _checks++; }
        // Core sessions are lightweight now: verify the same budget gate at task scratch admission,
        // rather than requiring an idle session to preallocate the legacy profile workspace.
        // Leave 1 MiB: even releasing a warm 47 MiB Core scratch cannot admit both the
        // declared 16 MiB operation state and the next 47 MiB scratch. Cold and warm must refuse.
        using (loader.Budget.Reserve(loader.Budget.CapacityBytes - loader.Budget.ReservedBytes - 1024 * 1024))
        {
            try { session.RunTokens([0]); throw new InvalidDataException("Over-budget task executed"); }
            catch (EngineException e) when (e.Code == EngineError.BudgetExceeded) { _checks++; }
            Check(loader.Budget.ActiveSessions == 1 && !session.InferenceSession.Snapshot.Busy, "Refused task leaked slot/writer");
        }
        // Keep a construction-time gate too: bounded runtime metadata cannot be admitted with zero headroom.
        using (loader.Budget.Reserve(loader.Budget.CapacityBytes - loader.Budget.ReservedBytes))
        {
            try { using var failed = model.CreateJevOsSession(); throw new InvalidDataException("Over-budget runtime created"); }
            catch (EngineException e) when (e.Code == EngineError.BudgetExceeded) { _checks++; }
            Check(loader.Budget.ActiveSessions == 1, "Refused runtime leaked slot");
        }
        model.Dispose();
        try { using var failed = model.CreateJevOsSession(); throw new InvalidDataException("Closing model admitted session"); }
        catch (EngineException e) when (e.Code == EngineError.ModelClosing) { _checks++; }
        Check(session.Run("Hello.", "Is this a greeting?").Answer, "Live session failed after owner close/cancellation");
        session.Dispose(); session.Dispose();
        try { session.TokenizePrompt("closed"); throw new InvalidDataException("Disposed session accepted call"); }
        catch (EngineException e) when (e.Code == EngineError.Disposed) { _checks++; }
    }
}
internal sealed record NumericResult(string Id, float NoLogit, float YesLogit, double YesProbability, double MaxLogitError, double ProbabilityError, double MaxTraceError, double MinTraceCosine);
internal sealed record TestReport(int Checks, NumericResult[] Results, long ReservedAfterDispose, int ActiveSessions, int ActiveCompute, int QueuedOperations);
[JsonSerializable(typeof(TestReport))]
[JsonSourceGenerationOptions(WriteIndented = true, PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase)]
internal partial class TestJsonContext : JsonSerializerContext;
