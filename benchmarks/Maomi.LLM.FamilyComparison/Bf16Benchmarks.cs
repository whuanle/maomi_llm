using System.Diagnostics;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Extensibility;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;

internal static class Bf16Benchmarks
{
    private sealed record Output(string Text, IReadOnlyList<int> Ids, int Prompt, int Cached, bool Limited);
    private static readonly InferenceSubmissionOptions Stream = new() { Streaming = true };

    internal static async Task Run(string root, string scenario, int samples)
    {
        (string text, int limit) = scenario switch
        {
            "sentence" => ("The train arrives at noon.", 32),
            "long" => (string.Join(' ', Enumerable.Repeat("The train arrives at noon.", 12)), 2),
            _ => throw new ArgumentException("Expected sentence or long.")
        };
        ArgumentOutOfRangeException.ThrowIfLessThan(samples, 1);
        Console.WriteLine("model,case,sample,prompt,generated,limited,first_ms,next_ms,total_ms,allocated,ids,text");
        await RunModel("hy-mt3", "hy-mt3-1.8b/maomi-hunyuan-bf16/model.safetensors",
            HunyuanTranslationRuntime.Adapter, async (model, runtime) =>
            {
                await using var session = runtime.CreateHunyuanTranslationSession(model, new() { MaxNewTokens = limit });
                await Measure("hy-mt3", () => session.Submit(new(text), Stream),
                    x => new(x.Text, x.TokenIds, x.InputTokenCount, x.CacheCount, x.ReachedTokenLimit));
            });
        await RunModel("plamo", "plamo-3-translate-0.8b/maomi-plamo-bf16/reference-v2-contextual-decoder/model.safetensors",
            PlamoTranslationRuntime.Adapter, async (model, runtime) =>
            {
                await using var session = runtime.CreatePlamoTranslationSession(model, new() { MaxNewTokens = limit });
                await Measure("plamo", () => session.Submit(new(text), Stream),
                    x => new(x.Text, x.TokenIds, x.InputTokenCount, x.CacheCount, x.ReachedTokenLimit));
            });
        await RunModel("index", "index-translate-2b/maomi-indextranslate-bf16/reference-v2-standalone-config/model.safetensors",
            IndexTranslateRuntime.Adapter, async (model, runtime) =>
            {
                await using var session = runtime.CreateIndexTranslateTranslationSession(model, new() { MaxNewTokens = limit });
                await Measure("index", () => session.Submit(new(text), Stream),
                    x => new(x.Text, x.TokenIds, x.InputTokenCount, x.CacheCount, x.ReachedTokenLimit));
            });

        async Task RunModel(string name, string path, ModelAdapter adapter, Func<LoadedModel, InferenceRuntime, Task> run)
        {
            var loader = new ModelLoader(new() { MaxControlledBytes = 7L << 30, MaxCpuConcurrency = 1 },
                adapters: new ModelAdapterRegistry(adapter));
            using var scheduler = loader.CpuScheduler;
            using (var model = loader.Load(Path.Combine(root, path)))
            await using (var runtime = model.CreateInferenceRuntime(new()
                { UseDedicatedWorkers = true, WorkerCount = 1, StreamBufferCapacity = 64 }))
                await run(model, runtime);
            if (loader.Budget.ReservedBytes != 0 || loader.Budget.ActiveSessions != 0)
                throw new InvalidOperationException($"Resources retained by {name}.");
        }

        async Task Measure<T>(string name, Func<InferenceTask<T>> submit, Func<T, Output> read)
        {
            Output? baseline = null;
            for (int sample = 0; sample <= samples; sample++)
            {
                var ids = new List<int>(limit);
                long allocated = GC.GetTotalAllocatedBytes(true);
                long first = 0, last = 0, start = Stopwatch.GetTimestamp();
                var task = submit();
                await foreach (var e in task.Events)
                {
                    if (e.IsTerminal) continue;
                    last = Stopwatch.GetTimestamp();
                    if (ids.Count == 0) first = last;
                    ids.Add(int.Parse(e.Delta!));
                }
                var result = await task.Completion;
                double total = Stopwatch.GetElapsedTime(start).TotalMilliseconds;
                allocated = GC.GetTotalAllocatedBytes(true) - allocated;
                if (result.Status != InferenceTaskStatus.Completed) throw new InvalidOperationException(result.Error?.Message);
                var output = read(result.Output!);
                baseline ??= output;
                if (ids.Count < 2 || !ids.SequenceEqual(output.Ids.Skip(output.Prompt)) ||
                    output.Cached != output.Ids.Count - 1 || output.Limited != baseline.Limited ||
                    !output.Ids.SequenceEqual(baseline.Ids) || output.Text != baseline.Text ||
                    (scenario == "long" && output.Prompt <= 64))
                    throw new InvalidDataException($"Unexpected generation for {name}.");
                if (sample == 0) continue;
                double ttft = Stopwatch.GetElapsedTime(start, first).TotalMilliseconds;
                double next = Stopwatch.GetElapsedTime(first, last).TotalMilliseconds / (ids.Count - 1);
                string translated = output.Text.Replace("\"", "\"\"");
                Console.WriteLine($"{name},{scenario},{sample},{output.Prompt},{ids.Count},{output.Limited}," +
                    $"{ttft:F3},{next:F3},{total:F3},{allocated},{string.Join(" ", output.Ids)},\"{translated}\"");
            }
        }
    }
}
