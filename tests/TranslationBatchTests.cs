using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
#if INDEX_TRANSLATE
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Request = Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateTranslationRequest;
#else
using Maomi.LLM.Runtime.Models.Translation.Plamo;
using Request = Maomi.LLM.Runtime.Models.Translation.Plamo.PlamoTranslationRequest;
#endif

static partial class Suite
{
    internal static async Task CheckBatch(string root)
    {
        var loader = Loader(permits: 4);
        using var cpu = loader.CpuScheduler;
        Request[] input = [new("The train arrives at noon."), new("Hello, world!"),
            new("The library will reopen next month after repairs to the main reading room.")];
        using (var model = loader.Load(File.Exists(root) ? root : Path.Combine(root, "model.safetensors")))
        {
            await using var runtime = model.CreateInferenceRuntime(new() { MaxOperationStateBytes = 105L << 20, StreamBufferCapacity = 64 });
#if INDEX_TRANSLATE
            var options = new IndexTranslateTranslationSessionOptions { MaxNewTokens = 12, ReuseLinearState = true, MaxRetainedLinearStates = 3 };
            await using var single = runtime.CreateIndexTranslateTranslationSession(model, options);
            await using var batch = runtime.CreateIndexTranslateTranslationBatchSession(model, options);
            await using var limited = model.CreateInferenceRuntime(new() { MaxOperationStateBytes = 85L << 20 });
            await using var pair = limited.CreateIndexTranslateTranslationBatchSession(model, options with { MaxNewTokens = 1 });
            Check.Throws<EngineException>(() => pair.Submit(input), "three states exceed pair allowance");
            var pairResult = await pair.Submit(input.AsSpan(0, 2)).Completion;
            Check.True(pairResult.Output?.All(r => r.ForcedEos && r.GeneratedTokenCount == 1) == true, "pair allowance and forced prefill");
#else
            var options = new PlamoTranslationSessionOptions { MaxNewTokens = 12, RetainedKvBlocks = 1 };
            await using var single = runtime.CreatePlamoTranslationSession(model, options);
            await using var batch = runtime.CreatePlamoTranslationBatchSession(model, options);
#endif
            var expected = input.Select(x => single.Submit(x).Completion.GetAwaiter().GetResult().Output!).ToArray();
#if INDEX_TRANSLATE
            int Count(Request request, CancellationToken ct = default) => model.CountIndexTranslateInputTokens(request, ct);
#else
            int Count(Request request, CancellationToken ct = default) => model.CountPlamoInputTokens(request, ct);
#endif
            for (int i = 0; i < input.Length; i++)
                Check.Equal(expected[i].InputTokenCount, Count(input[i]), "formatted input count");
            Check.Throws<OperationCanceledException>(() => Count(input[0], new(true)), "count cancellation");
            Console.WriteLine("Generated " + string.Join(",", expected.Select(x => x.GeneratedTokenCount)));
            Check.True(expected[1].GeneratedTokenCount < expected[0].GeneratedTokenCount &&
                expected[0].GeneratedTokenCount < expected[2].GeneratedTokenCount && expected[2].ForcedEos, "compaction fixture");
            var cancelled = batch.Submit(input, new() { Streaming = true });
            int steps = 0;
            await foreach (var e in cancelled.Events)
                if (!e.IsTerminal && ++steps == 4) Check.True(cancelled.Cancel(), "cancel during decode");
            Check.Equal(InferenceTaskStatus.Cancelled, (await cancelled.Completion).Status, "rollback");
            Check.Equal(0, batch.Snapshot.CachedTokenCount, "cancelled cache");
            var failure = await batch.Submit([input[0], new("test", TargetLanguage: "invalid")]).Completion;
            Check.True(failure.Status == InferenceTaskStatus.Failed && failure.Output is null &&
                batch.Snapshot.CachedTokenCount == 0, "rollback after first prompt");
            foreach (int[] order in new int[][] { [0, 1, 2], [2, 0], [1, 1], [1, 2, 1], [2, 1, 0] })
            {
                var submitted = order.Select(i => input[i]).ToArray();
                var task = batch.Submit(submitted, new() { Streaming = true });
                Array.Clear(submitted);
                var stream = order.Select(_ => new List<int>()).ToArray();
                await foreach (var e in task.Events)
                {
                    if (e.IsTerminal) continue;
                    var ids = e.Delta!.Split(',').Select(int.Parse).ToArray();
                    Check.Equal(order.Length, ids.Length, "stream width");
                    for (int i = 0; i < ids.Length; i++) if (ids[i] != -1) stream[i].Add(ids[i]);
                }
                var response = await task.Completion;
                Check.Equal(InferenceTaskStatus.Completed, response.Status, response.Error?.Message ?? "completion");
                Check.Equal(order.Length, response.Output!.Count, "output count");
                Check.Equal(response.Output.Sum(x => x.CacheCount), batch.Snapshot.CachedTokenCount, "cache coverage");
                for (int i = 0; i < order.Length; i++)
                {
                    var a = expected[order[i]];
                    var b = response.Output[i];
                    Check.Sequence(a.TokenIds, b.TokenIds, "independent token history");
                    Check.Sequence(a.GeneratedTokenIds, stream[i], "stream order");
                    Check.Equal((a.Text, a.ForcedEos, a.InputTokenCount, a.SourceTokenCount, a.CacheCount),
                        (b.Text, b.ForcedEos, b.InputTokenCount, b.SourceTokenCount, b.CacheCount), "independent result");
                }
            }
        }
        Check.True(cpu.HighWaterCompute <= 4 && cpu.ActiveCompute == 0, "CPU permits");
        Check.True(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0, "budget");
        Console.WriteLine("PASS batch parity, compacted rows, reordered inputs, streaming, rollback and reuse");
    }
}
