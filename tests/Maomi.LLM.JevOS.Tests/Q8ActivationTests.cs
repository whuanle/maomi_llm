using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Execution;
using Maomi.LLM.Runtime.Extensibility;
using V4 = Maomi.LLM.Runtime.Models.Jev.JevOS;
using V5 = Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

namespace Maomi.LLM.JevOS.Tests;

internal static class Q8ActivationTests
{
    private static readonly (string Evidence, string Question)[] Cases =
    [
        ("The store is closed on Sundays.", "Is the store open on Sunday?"),
        ("This is mildly irritating.", "How angry is the customer?\nScale from lowest to highest: calm < annoyed < angry < furious"
            + "\nIs the answer at the following level or higher?\nLevel: annoyed"),
        (string.Concat(Enumerable.Repeat(" Snow is forecast tomorrow.", 23)), "Will it snow?")
    ];

    internal static void Run(Dictionary<string, string> options, bool v5)
    {
        if (options.ContainsKey("--json") && !options.ContainsKey("--reference"))
            throw new ArgumentException("INT8 --json requires --reference.");
        string version = v5 ? "v5" : "v4";
        string path = options.GetValueOrDefault("--model", $"G:/models/maomi-bench/jevos-{version}/jevos-{version}-q8_0.gguf");
        string hash = v5 ? V5.JevOsRuntime.ModelSha256 : V4.JevOsRuntime.ModelSha256;
        using (var file = File.OpenRead(path))
            Check(Convert.ToHexStringLower(SHA256.HashData(file)) == hash, "Wrong Q8_0 checkpoint.");
        var streaming = v5 ? V5.JevOsRuntime.Int8Adapter : V4.JevOsRuntime.Int8Adapter;
        var packed = v5 ? V5.JevOsRuntime.PackedInt8Adapter : V4.JevOsRuntime.PackedInt8Adapter;
        var defaults = v5 ? V5.JevOsRuntime.CreateEngineOptions() : V4.JevOsRuntime.CreateEngineOptions();
        foreach (var adapter in new[] { streaming, packed })
            Reject(path, adapter, defaults with { CpuKernels = new() { Mode = CpuKernelMode.Scalar } },
                EngineError.UnsupportedInstructionSet);
        if (!Avx2.IsSupported || !Fma.IsSupported || !AvxVnni.IsSupported)
        {
            Reject(path, packed, defaults, EngineError.UnsupportedInstructionSet);
            Console.WriteLine($"PASS {version} unsupported INT8 hardware rejected.");
            return;
        }

        const long panelBytes = 16L * 1536 * (2 * 2048 + 3 * 4608) / 32 * 36;
        var ordinary = OrdinaryPredictions(path, v5);
        Check(ordinary[1] is > .44 and < .56, "Expected a borderline decision.");
        long resident = 0;
        double[]? expected = null;
        double[]? limits = null;
        foreach (var adapter in new[] { streaming, packed })
        {
            bool prepack = adapter == packed;
            var loader = new ModelLoader(defaults with { MaxCpuConcurrency = prepack ? 4 : 1 },
                adapters: new ModelAdapterRegistry(adapter));
            using var scheduler = loader.CpuScheduler;
            using (var model = loader.Load(path))
            {
                if (!prepack)
                    resident = model.ControlledBytes;
                else
                    Check(model.ControlledBytes - resident == panelBytes + 16 * 1024, "Q8 panel reservation mismatch.");
                using var v4Session = v5 ? null : V4.JevOsRuntime.CreateJevOsSession(model);
                using var v5Session = v5 ? V5.JevOsRuntime.CreateJevOsSession(model) : null;
                double RunOne((string Evidence, string Question) row) => v5
                    ? v5Session!.Run(row.Evidence, row.Question).YesProbability
                    : v4Session!.Run(row.Evidence, row.Question).YesProbability;
                var actual = Cases.Select(RunOne).ToArray();
                Check(actual[0] != ordinary[0], "Expected the INT8 activation path.");
                Check(actual[1] == ordinary[1], "Borderline decision must use the full-precision replay.");
                expected ??= actual;
                Check(actual.SequenceEqual(expected) && Cases.Select(RunOne).SequenceEqual(expected), "Q8 mode or header drift.");
                var batch = v5
                    ? v5Session!.RunBatch(Cases).Select(r => r.YesProbability)
                    : v4Session!.RunBatch(Cases).Select(r => r.YesProbability);
                Check(batch.SequenceEqual(expected), "Packed prompt positions changed Q8 output.");
                double RunTokens(int count) => v5
                    ? v5Session!.RunTokens(new int[count]).YesProbability
                    : v4Session!.RunTokens(new int[count]).YesProbability;
                double[] edges = [RunTokens(1), RunTokens(512)];
                limits ??= edges;
                Check(edges.All(p => p is >= 0 and <= 1) && edges.SequenceEqual(limits),
                    "Q8 single-row or maximum-length projection changed across modes.");
                if (prepack && options.TryGetValue("--reference", out string? reference))
                {
                    Int8Tests.Compare(reference, options.GetValueOrDefault("--json"), hash,
                        prompt => v5 ? v5Session!.TokenizePrompt(prompt) : v4Session!.TokenizePrompt(prompt),
                        prompt =>
                        {
                            if (v5)
                            {
                                var result = v5Session!.RunPrompt(prompt);
                                return new(result.NoLogit, result.YesLogit, result.YesProbability, result.PromptTokens);
                            }
                            var answer = v4Session!.RunPrompt(prompt);
                            return new(answer.NoLogit, answer.YesLogit, answer.YesProbability, answer.PromptTokens);
                        });
                }
            }
            Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0, "Q8 budget leak.");
        }
        Reject(path, packed, defaults with { MaxControlledBytes = resident }, EngineError.BudgetExceeded);
        Console.WriteLine($"PASS {version} INT8 on-demand and prepacked, 1/4 workers, batch, cache, budget and release.");
    }

    private static double[] OrdinaryPredictions(string path, bool v5)
    {
        if (v5)
        {
            using var handle = V5.JevOsRuntime.Load(path);
            return Cases.Select(row => handle.Session.Run(row.Evidence, row.Question).YesProbability).ToArray();
        }
        using var model = V4.JevOsRuntime.Load(path);
        return Cases.Select(row => model.Session.Run(row.Evidence, row.Question).YesProbability).ToArray();
    }

    private static void Reject(string path, ModelAdapter adapter, EngineOptions options, EngineError code)
    {
        var loader = new ModelLoader(options, adapters: new ModelAdapterRegistry(adapter));
        using var scheduler = loader.CpuScheduler;
        try
        {
            using var model = loader.Load(path);
            throw new InvalidDataException($"Expected {code}.");
        }
        catch (EngineException error) when (error.Code == code) { }
        Check(loader.Budget.ReservedBytes == 0, "Rejected Q8 load retained memory.");
    }

    private static void Check(bool value, string message)
    {
        if (!value) throw new InvalidDataException(message);
    }
}
