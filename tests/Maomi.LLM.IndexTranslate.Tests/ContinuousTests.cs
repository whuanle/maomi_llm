using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Inference;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Item = Maomi.LLM.Runtime.Models.Translation.IndexTranslate.IndexTranslateTranslationItem;

static partial class Suite
{
    internal static async Task CheckContinuous(string root)
    {
        static void Same(IndexTranslateTranslationResult a, IndexTranslateTranslationResult b)
        {
            Check.Equal(a.Text, b.Text, "text");
            Check.Sequence(a.TokenIds, b.TokenIds, "tokens");
            Check.Equal(a.SourceTokenCount, b.SourceTokenCount, "source");
            Check.Equal(a.InputTokenCount, b.InputTokenCount, "prompt");
            Check.Equal(a.ForcedEos, b.ForcedEos, "limit");
            Check.Equal(a.CacheCount, b.CacheCount, "KV");
        }

        static async Task Throws<T>(Task work) where T : Exception
        {
            try { await work; }
            catch (T) { return; }
            throw new Exception($"Expected {typeof(T).Name}");
        }

        var loader = Loader(permits: 4);
        using var scheduler = loader.CpuScheduler;
        using (var model = loader.Load(File.Exists(root) ? root : Path.Combine(root, "model.safetensors")))
        {
            await using var runtime = model.CreateInferenceRuntime(new()
            {
                WorkerCount = 1, MaxOperationStateBytes = 105L << 20, MaxRetainedInputBytes = 512 << 10,
                MaxEventsPerTask = 1, MaxTerminalRecords = 0, UseDedicatedWorkers = true
            });
            var options = new IndexTranslateTranslationSessionOptions
                { MaxNewTokens = 8, ReuseLinearState = true, MaxRetainedLinearStates = 3 };
            await using var session = runtime.CreateIndexTranslateContinuousSession(model, 3, options);
            await using var single = runtime.CreateIndexTranslateTranslationSession(model, options);
            IndexTranslateTranslationRequest a = new("Hello, world!");
            IndexTranslateTranslationRequest b = new("The library will reopen next month after repairs to the main reading room.");
            var shortRow = (await single.Submit(a).Completion).Output!;
            var longRow = (await single.Submit(b).Completion).Output!;
            Check.True(shortRow.GeneratedTokenCount + 1 < longRow.GeneratedTokenCount && longRow.ForcedEos, "EOS fixture");

            Check.Throws<ArgumentOutOfRangeException>(() => runtime.CreateIndexTranslateContinuousSession(model, 0), "zero slots");
            Check.Throws<ArgumentOutOfRangeException>(() => runtime.CreateIndexTranslateContinuousSession(model, 4), "four slots");
            int polls = 0;
            Item? Source() { polls++; return new(a); }
            await Throws<OperationCanceledException>(session.DrainAsync(Source, new(true)));
            await using (var limited = model.CreateInferenceRuntime(new() { MaxOperationStateBytes = 85L << 20 }))
            await using (var rejected = limited.CreateIndexTranslateContinuousSession(model))
                await Throws<EngineException>(rejected.DrainAsync(Source));
            Check.Equal(0, polls, "no read before admission");
            Check.Equal(0, await session.DrainAsync(() => null), "empty");
            Console.WriteLine("PASS admission before pull, empty, pre-cancel, width and budget");

            Item[] jobs = [new(b), new(a), new(b), new(a)];
            int next = 0, attempts = 0;
            Item? Pull()
            {
                if (++attempts == 2 || next == jobs.Length) return null;
                if (next == 3) Check.True(jobs[1].Completion.IsCompletedSuccessfully && !jobs[0].Completion.IsCompleted, "early reply");
                return jobs[next++];
            }
            Check.Equal(4, await session.DrainAsync(Pull), "late arrival");
            for (int i = 0; i < jobs.Length; i++) Same(i % 2 == 0 ? longRow : shortRow, await jobs[i].Completion);
            Check.True(jobs.All(x => x.PeakBatchSize == 3), "peak decoded width");
            await Throws<EngineException>(session.DrainAsync(() => jobs[0]));
            Same(longRow, await jobs[0].Completion);
            Console.WriteLine("PASS empty poll while active, early delivery, slot reuse, no double transfer");

            using var cancel = new CancellationTokenSource();
            Item[] invalid = [new(b, cancel.Token), new(a, new(true)), new(new(" ")), new(new("x", "unknown")),
                new(new(new string('a', 65537))), new(new("x", new string('x', 33))),
                new(new("x", TargetLanguage: new string('y', 33))), new(b)];
            next = 0;
            Check.Equal(invalid.Length, await session.DrainAsync(() =>
            {
                if (next == 2) cancel.Cancel(); // One rejected input has already allowed one decoder step.
                return next < invalid.Length ? invalid[next++] : null;
            }), "row isolation");
            Check.True(invalid[0].Completion.IsCanceled && invalid[1].Completion.IsCanceled, "row cancellation");
            for (int i = 2; i < invalid.Length - 1; i++)
            {
                if (i == 3) await Throws<EngineException>(invalid[i].Completion);
                else await Throws<ArgumentException>(invalid[i].Completion);
            }
            Same(longRow, await invalid[^1].Completion);
            var first = new Item(b);
            var denied = Enumerable.Range(0, 12).Select(_ => new Item(a, new(true))).ToArray();
            next = 0;
            Check.Equal(13, await session.DrainAsync(() =>
            {
                if (next == 0) { next++; return first; }
                if (next == 9) Check.True(first.Completion.IsCompletedSuccessfully, "starved behind invalid requests");
                return next <= denied.Length ? denied[next++ - 1] : null;
            }), "invalid stream");
            Same(longRow, await first.Completion);
            Check.True(denied.All(i => i.Completion.IsCanceled), "rejected stream");
            Console.WriteLine("PASS invalid input, cancellation during decode, progress under repeated rejection");

            Item[] fault = [new(a), new(b), new(b)];
            next = 0;
            await Throws<EngineException>(session.DrainAsync(() => next < fault.Length
                ? fault[next++] : throw new InvalidOperationException("source error")));
            Same(shortRow, await fault[0].Completion);
            await Throws<EngineException>(fault[1].Completion);
            await Throws<EngineException>(fault[2].Completion);
            Check.Equal(0, session.Snapshot.CachedTokenCount, "window rollback");
            var retry = new Item(a);
            next = 0;
            Check.Equal(1, await session.DrainAsync(() => next++ == 0 ? retry : null), "retry");
            Same(shortRow, await retry.Completion);
            using var stop = new CancellationTokenSource();
            var live = new Item(b);
            var pending = new Item(a);
            next = 0;
            await Throws<OperationCanceledException>(session.DrainAsync(() =>
            {
                if (next++ == 0) return live;
                stop.Cancel();
                return pending;
            }, stop.Token));
            Check.True(live.Completion.IsCanceled && pending.Completion.IsCanceled, "cancel after transfer");
            Console.WriteLine("PASS callback failure after early delivery, rollback, retry and cancellation of both active and pending items");

            await using (var one = runtime.CreateIndexTranslateContinuousSession(model, 1, options with { MaxNewTokens = 1 }))
            {
                var count = 512 / shortRow.InputTokenCount + 1;
                var rows = Enumerable.Range(0, count).Select(_ => new Item(a)).ToArray();
                next = 0;
                int total = await one.DrainAsync(() => next == rows.Length ? null : rows[next++]);
                Check.Equal(count, total, "no early exit even when every prefill ends");
                Check.Equal(4L, one.Snapshot.Revision, "two resets and two commits");
                Check.Equal(shortRow.InputTokenCount, one.Snapshot.CachedTokenCount, "deferred head after reset");
                foreach (var item in rows)
                {
                    var row = await item.Completion;
                    Check.True(row.ForcedEos && row.GeneratedTokenCount == 1 && item.PeakBatchSize == 1, "one token");
                    Check.Sequence(shortRow.TokenIds.Take(shortRow.InputTokenCount), row.TokenIds.SkipLast(1), "prompt");
                }
            }
            Console.WriteLine("PASS one slot, all prefill-only, automatic KV reset and deferred head");

            var closing = new Item(b);
            var pulled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            next = 0;
            var running = session.DrainAsync(() =>
            {
                if (next++ != 0) return null;
                pulled.SetResult();
                return closing;
            });
            await pulled.Task;
            await Throws<EngineException>(session.DrainAsync(() => null));
            await session.DisposeAsync();
            Check.True(closing.Completion.IsCanceled, "dispose waits for item");
            await Throws<OperationCanceledException>(running);
            await Throws<ObjectDisposedException>(session.DrainAsync(() => null));
            Console.WriteLine("PASS busy guard, disposal and closed admission");
        }
        Check.True(loader.Budget.ReservedBytes == 0 && loader.Budget.ActiveSessions == 0 &&
            scheduler.ActiveCompute == 0 && scheduler.HighWaterCompute <= 4, "resource leak");
        Console.WriteLine("PASS resource release");
    }
}
