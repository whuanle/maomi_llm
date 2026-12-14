using System.Diagnostics;
using System.Text.Json;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Decision;
using Maomi.LLM.Runtime.Models.Decision.VerdictSmall;
using Maomi.LLM.Runtime.Models.Decision.WattFlash;
using Maomi.LLM.Runtime.Models.Jev.JevOS.V5;

internal static class Program
{
    private const string Evidence = "artifacts/jevos-inference-migration/20261209-model-expansion-01a25920";
    public static async Task<int> Main(string[] args)
    {
        try
        {
            if (OperatingSystem.IsWindows() && Environment.GetEnvironmentVariable("DECISION_CPU_MASK") is string mask)
                Process.GetCurrentProcess().ProcessorAffinity = nint.Parse(mask);
            int iterations = args.Length > 0 ? int.Parse(args[0]) : 3;
            if (iterations is < 0 or > 100) throw new ArgumentOutOfRangeException(nameof(args));
            string output = args.Length > 1 ? args[1] : Path.Combine("artifacts","community-decision-benchmarks",Guid.NewGuid().ToString("N"),"benchmark.json");
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(output))!);
            using var writer = new Utf8JsonWriter(File.Create(output), new() { Indented = true });
            writer.WriteStartObject(); writer.WriteString("utc", DateTimeOffset.UtcNow);
            writer.WriteBoolean("dynamicCode", System.Runtime.CompilerServices.RuntimeFeature.IsDynamicCodeSupported);
            writer.WriteNumber("logicalProcessors", Environment.ProcessorCount);
            writer.WriteString("measurementLimit", "Shared Windows host; other model/AOT/CPU jobs may overlap. Process-wide managed allocation includes worker threads. Single fixed routing request, no capacity or stable speedup claim.");
            writer.WritePropertyName("models"); writer.WriteStartArray();
            foreach (string name in new[] { "jevos-v5", "verdict-small", "watt-flash-0.1" }) await Run(name, iterations, writer);
            writer.WriteEndArray(); writer.WriteEndObject(); writer.Flush();
            Console.WriteLine("PASS public package/task inference, numeric probes, distinct TaskIds and final four counters zero");
            return 0;
        }
        catch (Exception e) { Console.Error.WriteLine(e); return 1; }
    }
    private static async Task Run(string name, int iterations, Utf8JsonWriter writer)
    {
        bool v5 = name == "jevos-v5";
        var adapter = v5 ? JevOsRuntime.Adapter : name == "verdict-small" ? VerdictSmallRuntime.Adapter : WattFlashRuntime.Adapter;
        string path = v5 ? "G:/models/maomi-bench/jevos-v5/jevos-v5-q8_0.gguf" : $"G:/models/maomi-bench/{name}/{name}-maomi-f32.gguf";
        var optionsPolicy = (v5 ? JevOsRuntime.CreateEngineOptions() : name == "verdict-small" ? VerdictSmallRuntime.CreateEngineOptions() : WattFlashRuntime.CreateEngineOptions()) with { MaxCpuConcurrency = 1, MaxSessions = 2 };
        var loader = new ModelLoader(optionsPolicy, adapters: new ModelAdapterRegistry(adapter));
        using var cpu = loader.CpuScheduler;
        long start = Stopwatch.GetTimestamp(), loadAlloc = GC.GetTotalAllocatedBytes(true);
        writer.WriteStartObject(); writer.WriteString("model", name);
        using (var model = loader.Load(path))
        {
            writer.WriteNumber("loadMs", Stopwatch.GetElapsedTime(start).TotalMilliseconds);
            writer.WriteNumber("loadManagedBytes", GC.GetTotalAllocatedBytes(true) - loadAlloc);
            writer.WriteNumber("controlledModelBytes", model.ControlledBytes);
            writer.WriteString("kernel", model.Kernels.Mode.ToString()); writer.WriteBoolean("fma", model.Kernels.UsesFma);
            await using var runtime = model.CreateInferenceRuntime(new() { WorkerCount = 1, MaxSessions = 2, MaxTerminalRecords = 0 });
            using var inputs = JsonDocument.Parse(File.ReadAllBytes(Evidence + "/community-inputs.json"));
            var input = inputs.RootElement[0].GetProperty("request");
            var q = input.GetProperty("questions").GetProperty("route");
            string state = input.GetProperty("state").GetString()!, instruction = q.GetProperty("instructions").GetString()!;
            var options = q.GetProperty("criteria").EnumerateObject().Select(p => new DecisionOption(p.Name, p.Value.GetString())).ToArray();
            double[] expected;
            if (v5)
            {
                using var reference = JsonDocument.Parse(File.ReadAllBytes(Evidence + "/jevos-v5-reference.json"));
                expected = reference.RootElement.GetProperty("cases").EnumerateArray().Where(r => r.GetProperty("id").GetString()!.StartsWith("routing-billing-0-", StringComparison.Ordinal)).Select(r => r.GetProperty("yesProbability").GetDouble()).ToArray();
                double total = expected.Sum(); expected = expected.Select(p => p / total).ToArray();
            }
            else
            {
                using var reference = JsonDocument.Parse(File.ReadAllBytes($"{Evidence}/{name}-reference.json"));
                expected = reference.RootElement.GetProperty("cases")[0].GetProperty("answers")[0].GetProperty("probabilities").EnumerateArray().Select(p => p.GetDouble()).ToArray();
            }
            await using var jev = v5 ? model.CreateJevOsInferenceSession(runtime) : null;
            await using var native = v5 ? null : name == "verdict-small" ? model.CreateVerdictSmallInferenceSession(runtime) : model.CreateWattFlashInferenceSession(runtime);
            var seen = new HashSet<string>(StringComparer.Ordinal);
            writer.WritePropertyName("runs"); writer.WriteStartArray();
            for (int i = 0; i <= iterations; i++)
            {
                var process = Process.GetCurrentProcess(); process.Refresh(); var beforeCpu = process.TotalProcessorTime;
                long allocated = GC.GetTotalAllocatedBytes(true); start = Stopwatch.GetTimestamp();
                string id; double[] probabilities;
                if (v5)
                {
                    var task = jev!.Submit(JevOsRequest.Choose(state, instruction, options.Select(o => o.Label + ": " + o.Description).ToArray()));
                    id = task.TaskId.ToString(); var result = await task.Completion;
                    if (result.Status != InferenceTaskStatus.Completed) throw new InvalidDataException(result.Error?.Message);
                    probabilities = result.Output!.Choice!.Probabilities.ToArray();
                }
                else
                {
                    var task = native!.Submit(DecisionWork.Run(DecisionRequest.Choose(state, instruction, options)));
                    id = task.TaskId.ToString(); var result = await task.Completion;
                    if (result.Status != InferenceTaskStatus.Completed) throw new InvalidDataException(result.Error?.Message);
                    probabilities = result.Output!.Result!.Answers[0].Probabilities.ToArray();
                }
                double elapsed = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                long bytes = GC.GetTotalAllocatedBytes(true) - allocated; process.Refresh();
                if (!seen.Add(id) || probabilities.Length != expected.Length || probabilities.Zip(expected, (a, b) => Math.Abs(a - b)).Max() > .002 || Array.IndexOf(probabilities, probabilities.Max()) != Array.IndexOf(expected, expected.Max())) throw new InvalidDataException("Public routing reference/TaskId gate failed: " + name);
                writer.WriteStartObject(); writer.WriteNumber("iteration", i); writer.WriteBoolean("first", i == 0); writer.WriteString("taskId", id);
                writer.WriteNumber("elapsedMs", elapsed); writer.WriteNumber("managedAllocatedBytes", bytes);
                writer.WriteNumber("processCpuMs", (process.TotalProcessorTime - beforeCpu).TotalMilliseconds);
                writer.WriteNumber("workingSetBytes", process.WorkingSet64); writer.WriteNumber("controlledBytesAfter", loader.Budget.ReservedBytes);
                writer.WritePropertyName("probabilities"); writer.WriteStartArray(); foreach (double p in probabilities) writer.WriteNumberValue(p); writer.WriteEndArray(); writer.WriteEndObject(); writer.Flush();
                Console.WriteLine($"{name} {(i == 0 ? "first" : "warm")} {elapsed:F3}ms, allocated={bytes}, task={id}");
            }
            writer.WriteEndArray();
        }
        if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0 || cpu.ActiveCompute != 0 || cpu.QueuedOperations != 0) throw new InvalidDataException(name + " resource leak");
        writer.WriteBoolean("fourCountersZero", true); writer.WriteEndObject(); writer.Flush();
    }
}
