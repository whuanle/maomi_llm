using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;

internal static partial class Program
{
    private static void ParallelDecisions()
    {
        foreach (string name in new[] { "verdict-small", "watt-flash-0.1" })
        foreach (bool native in new[] { false, true })
        {
            bool watt = name == "watt-flash-0.1";
            var options = watt ? WattFlashRuntime.CreateEngineOptions() : VerdictSmallRuntime.CreateEngineOptions();
            var loader = new ModelLoader(options with { MaxCpuConcurrency = 4 }, adapters: new ModelAdapterRegistry(Adapter(name)));
            using var cpu = loader.CpuScheduler;
            using (var model = loader.Load(native ? $"G:/models/maomi-bench/{name}/model.safetensors" : ModelPath(name)))
            using (var serial = new DecisionSession(model, Adapter(name), NativeProgram(name, model)))
            using (var shared = watt ? model.CreateWattFlashSession() : model.CreateVerdictSmallSession())
            {
                foreach (int count in new[] { 1, 7 })
                {
                    var request = DecisionRequest.Choose(string.Join(" ", Enumerable.Repeat("The train arrives at noon.", count)),
                        "Is there a train at noon?", [new("No"), new("Yes")]);
                    var reference = serial.Run(request);
                    try
                    {
                        shared.Run(request, new CancellationToken(true));
                        throw new InvalidDataException("Ignored decision cancellation.");
                    }
                    catch (OperationCanceledException) { }
                    var result = shared.Run(request);
                    Check(reference.ComputedTokens == result.ComputedTokens &&
                        reference.Answers[0].Logits.SequenceEqual(result.Answers[0].Logits) &&
                        reference.Answers[0].Probabilities.SequenceEqual(result.Answers[0].Probabilities), "Parallel decision mismatch.");
                }
                if (model.Kernels.Mode == Maomi.LLM.Runtime.Execution.CpuKernelMode.Avx2)
                    Check(cpu.HighWaterCompute is > 1 and <= 4, "Decision CPU limit.");
            }
            Check(cpu.ActiveCompute == 0 && loader.Budget.ReservedBytes == 0, "Decision helper or memory leak.");
        }
    }

    private static void NativeCpu()
    {
        if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("DECISION_CPU_MASK") is string mask)
            Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
        foreach (string name in new[] { "verdict-small", "watt-flash-0.1" })
        foreach (bool native in new[] { false, true })
        {
            bool watt = name == "watt-flash-0.1";
            var options = watt ? WattFlashRuntime.CreateEngineOptions() : VerdictSmallRuntime.CreateEngineOptions();
            var loader = new ModelLoader(options, adapters: new ModelAdapterRegistry(Adapter(name)));
            using var cpu = loader.CpuScheduler;
            using (var model = loader.Load(native ? $"G:/models/maomi-bench/{name}/model.safetensors" : ModelPath(name)))
            {
                var program = NativeProgram(name, model);
                using var session = new DecisionSession(model, Adapter(name), program);
                using var reference = JsonDocument.Parse(File.ReadAllBytes($"{Evidence}/{name}-reference.json"));
                using var extension = JsonDocument.Parse(File.ReadAllBytes(ExtensionReference + (watt ? "/watt-extension.json" : "/verdict-extension.json")));
                foreach (bool large in new[] { false, true })
                {
                    var row = large ? extension.RootElement.GetProperty("cases")[watt ? 0 : 12] : reference.RootElement.GetProperty("cases")[0];
                    var input = large && !watt
                        ? new DecisionRequest(VerdictSmallState.Render(row.GetProperty("state")),
                            [DecisionQuestion.Choose("answer", "Classify.", [new("billing", "Payments and refunds"), new("technical", "Errors and outages")])], true)
                        : ParseRequest(row.GetProperty("request"), true);
                    var expected = large && !watt ? new[] { row } : row.GetProperty("answers").EnumerateArray().ToArray();
                    int workspace = program.GetWorkspaceBytes(DecisionWork.Run(input));
                    string? first = null;
                    for (int i = 0; i <= (large ? 1 : 3); i++)
                    {
                        long start = Stopwatch.GetTimestamp();
                        var result = session.Run(input);
                        double ms = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                        Check(result.Answers.Count == expected.Length, "Answer count");
                        for (int j = 0; j < expected.Length; j++) CheckAnswer(result.Answers[j], expected[j]);
                        var logits = result.Answers.SelectMany(a => a.Logits).ToArray();
                        string digest = Convert.ToHexStringLower(SHA256.HashData(MemoryMarshal.AsBytes(logits.AsSpan())));
                        first ??= digest;
                        Check(first == digest, "Repeated logits differ");
                        Console.WriteLine(FormattableString.Invariant($"CPU,{name},{(native ? "safetensors" : "gguf")},{row.GetProperty("id").GetString()},{result.ComputedTokens},{workspace},{i},{ms:F3},{digest}"));
                    }
                }
            }
            Check(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 && cpu.ActiveCompute == 0 && cpu.QueuedOperations == 0, "CPU test ledger");
        }
    }
}
