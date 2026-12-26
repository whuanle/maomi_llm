using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.Hunyuan;

static partial class Suite
{
    internal static async Task CheckBatch(string root)
    {
        var loader = Loader(workers: 4);
        using var scheduler = loader.CpuScheduler;
        HunyuanTranslationRequest[] inputs = [new("The train arrives at noon."), new("Hello, world!"),
            new("The next train to London will leave in ten minutes.")];
        using (var model = loader.Load(File.Exists(root) ? root : Path.Combine(root, "model.safetensors")))
        {
            await using var runtime = model.CreateInferenceRuntime(new() { MaxSessions = 5, StreamBufferCapacity = 64 });
            var options = new HunyuanTranslationSessionOptions { MaxNewTokens = 9, RetainedKvBlocks = 1 };
            await using var batch = runtime.CreateHunyuanTranslationBatchSession(model, options);
            await using var single = runtime.CreateHunyuanTranslationSession(model, options);
            var expected = inputs.Select(x => Completed(single.Submit(x))).ToArray();
            for (int i = 0; i < inputs.Length; i++)
                Check.Equal(expected[i].InputTokenCount, model.CountHunyuanInputTokens(inputs[i]), "formatted input count");
            Check.Throws<OperationCanceledException>(() => model.CountHunyuanInputTokens(inputs[0], new(true)), "count cancellation");
            Check.True(expected[1].GeneratedTokenCount < expected[0].GeneratedTokenCount &&
                expected[0].GeneratedTokenCount < expected[2].GeneratedTokenCount && expected[2].ForcedEos,
                "fixture exercises removal of the middle row, then the first, then a forced end");

            Check.Throws<ArgumentOutOfRangeException>(() => batch.Submit([inputs[0]]), "one row");
            Check.Throws<ArgumentOutOfRangeException>(() => batch.Submit([.. inputs, inputs[0]]), "four rows");
            Check.Throws<ArgumentNullException>(() => batch.Submit([null!, inputs[1]]), "null row");
            Check.ThrowsEngine(EngineError.StaleSessionRevision, () => batch.Submit(inputs, new() { ExpectedRevision = -1 }), "stale");

            var cancel = batch.Submit(inputs, new() { Streaming = true });
            Check.ThrowsEngine(EngineError.SessionBusy, () => batch.Submit(inputs), "busy");
            int steps = 0;
            await foreach (var e in cancel.Events)
                if (!e.IsTerminal && ++steps == 4) Check.True(cancel.Cancel(), "cancel after a shared decode");
            Check.Equal(InferenceTaskStatus.Cancelled, (await cancel.Completion).Status, "batch rollback");
            Check.Equal(0, batch.Snapshot.CachedTokenCount, "cancelled cache empty");

            var invalid = await batch.Submit([inputs[0], new("test", TargetLanguage: "invalid")]).Completion;
            Check.True(invalid.Status == InferenceTaskStatus.Failed && invalid.Output is null &&
                batch.Snapshot.CachedTokenCount == 0, "invalid second prompt rolls back the first");

            foreach (var order in new int[][] { [0, 1, 2], [2, 0], [1, 1], [1, 2, 1] })
            {
                var submitted = order.Select(i => inputs[i]).ToArray();
                var task = batch.Submit(submitted, new() { Streaming = true, ExpectedRevision = batch.Snapshot.Revision });
                Array.Clear(submitted);
                var emitted = order.Select(_ => new List<int>()).ToArray();
                await foreach (var e in task.Events)
                {
                    if (e.IsTerminal) continue;
                    var ids = e.Delta!.Split(',').Select(int.Parse).ToArray();
                    Check.Equal(order.Length, ids.Length, "stable stream indices");
                    for (int i = 0; i < ids.Length; i++)
                        if (ids[i] != -1) emitted[i].Add(ids[i]);
                }
                var result = await task.Completion;
                Check.Equal(InferenceTaskStatus.Completed, result.Status, result.Error?.Message ?? "terminal status");
                Check.Equal(order.Length, result.Output!.Count, "batch length");
                Check.Equal(result.Output.Sum(x => x.CacheCount), batch.Snapshot.CachedTokenCount, "sum of live KV positions");
                for (int i = 0; i < order.Length; i++)
                {
                    var a = expected[order[i]];
                    var b = result.Output[i];
                    Check.Sequence(a.GeneratedTokenIds, emitted[i], "stream matches independent generation");
                    Check.Sequence(a.TokenIds, b.TokenIds, "complete independent IDs");
                    Check.Equal((a.Text, a.SourceTokenCount, a.InputTokenCount, a.ForcedEos, a.CacheCount),
                        (b.Text, b.SourceTokenCount, b.InputTokenCount, b.ForcedEos, b.CacheCount), "output fields");
                }
            }
            var local = options with { MaxNewTokens = 2, MaxProjectionThreads = 1 };
            await using var localBatch = runtime.CreateHunyuanTranslationBatchSession(model, local);
            await using var localSingle = runtime.CreateHunyuanTranslationSession(model, local);
            var parallelOff = await localBatch.Submit(inputs).Completion;
            Check.Equal(InferenceTaskStatus.Completed, parallelOff.Status, "local batch");
            for (int i = 0; i < inputs.Length; i++)
                Check.Sequence(Completed(localSingle.Submit(inputs[i])).TokenIds, parallelOff.Output![i].TokenIds, "local parity");
            await using var promptOnly = runtime.CreateHunyuanTranslationBatchSession(model, options with { MaxNewTokens = 1 });
            var firstOnly = await promptOnly.Submit(inputs).Completion;
            Check.Equal(InferenceTaskStatus.Completed, firstOnly.Status, "no decode step");
            Check.True(firstOnly.Output!.All(r => r.ForcedEos && r.GeneratedTokenCount == 1 &&
                r.CacheCount == r.InputTokenCount && r.GeneratedTokenIds[0] == HunyuanProfile.EndId), "all rows finish at prefill");
            Check.True(scheduler.HighWaterCompute <= 4 && scheduler.ActiveCompute == 0, "shared permit ceiling");
        }
        Check.True(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0, "batch resources released");
        Console.WriteLine("PASS batch parity, compacted rows, cancellation, failure, retry, streaming, ownership and CPU budget");
    }
}
