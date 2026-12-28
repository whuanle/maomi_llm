using Maomi.LLM.Models;
using Maomi.LLM.Runtime.Models.Embedding;
using Maomi.LLM.Web;
using Microsoft.AspNetCore.Http;
using Microsoft.Extensions.Configuration;
using Runner = System.Func<string[], System.Threading.CancellationToken,
    System.Threading.Tasks.Task<System.Collections.Generic.IReadOnlyList<Maomi.LLM.Runtime.Models.Embedding.EmbeddingResult>>>;

internal static class EmbeddingWebTests
{
    private const string Model = "bge-small-zh-v1.5";

    public static async Task Main(string[] args)
    {
        await QueueExpiration();
        await BatchIsolation();
        await UnloadAndRetry();
        await Priority();
        await FailedBatch();
        await BatchBounds();
        await JevEmbedBounds();
        await AllCancelled();
        if (Environment.ProcessorCount >= 2)
        {
            await Burst(true, 4);
            await Burst(false, 7);
            await LongQueue(longWorkers: 2, aged: false, expectPasses: 3);
            await LongQueue(longWorkers: 1, aged: false, expectPasses: 12);
            await LongQueue(longWorkers: 1, aged: true, expectPasses: 3);
            await LongQueue(longWorkers: 1, aged: false, expectPasses: 3, cancelOnlyLong: true);
        }
        if (args.Length > 0)
            foreach (var id in args.Skip(1).DefaultIfEmpty(Model))
            {
                await Real(args[0], id, false);
                await Real(args[0], id, true);
            }
        if (Environment.ProcessorCount >= 2 && args.Contains(Model) && args.Contains("minilm-l6-v2"))
            await ReuseAcrossModels(args[0]);
        Console.WriteLine("PASS embedding web queue, timeout, fairness, cancellation, unload, retry and failure isolation");
    }

    private static EmbeddingDispatcher Create(int queue = 16, int timeout = 10000, int batch = 8,
        bool packed = false, bool jevBatch = false, int workers = 1, bool balance = true, int? longWorkers = null) =>
        new(new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?>
        {
            ["MAOMI_EMBEDDING_CPU"] = workers.ToString(), ["MAOMI_EMBEDDING_WORKERS"] = workers.ToString(),
            ["MAOMI_EMBEDDING_BALANCE"] = balance ? "1" : "0",
            ["MAOMI_EMBEDDING_LONG_WORKERS"] = longWorkers?.ToString(),
            ["MAOMI_EMBEDDING_QUEUE"] = queue.ToString(),
            ["MAOMI_EMBEDDING_QUEUE_MS"] = timeout.ToString(),
            ["MAOMI_EMBEDDING_BATCH"] = batch.ToString(),
            ["MAOMI_EMBEDDING_JEVEMBED_BATCH"] = jevBatch ? "1" : "0",
            ["MAOMI_EMBEDDING_PACKED"] = packed ? "1" : "0"
        }).Build());

    private static void Check(bool value, string reason)
    {
        if (!value) throw new InvalidOperationException(reason);
    }

    private static TaskCompletionSource Signal() => new(TaskCreationOptions.RunContinuationsAsynchronously);
    private static async Task Status(Task<IResult> result, int expected)
    {
        var actual = (await result.WaitAsync(TimeSpan.FromSeconds(10)) as IStatusCodeHttpResult)?.StatusCode;
        Check(actual == expected, $"Expected {expected} but got {actual}");
    }

    private static async Task Cancelled(Task<IResult> result)
    {
        try { await result.WaitAsync(TimeSpan.FromSeconds(5)); }
        catch (OperationCanceledException) { return; }
        throw new InvalidOperationException("Request was not cancelled.");
    }

    private static async Task Drained(EmbeddingDispatcher dispatcher, SemaphoreSlim gate, long? bytes = 0)
    {
        for (int i = 0; i < 500; i++)
        {
            var s = dispatcher.Snapshot();
            if (s.Queued == 0 && s.Running == 0 && gate.CurrentCount == 1 && (bytes is null || s.ControlledBytes == bytes))
                return;
            await Task.Delay(10);
        }
        throw new InvalidOperationException("Leaked work or reservation: " + dispatcher.Snapshot());
    }

    private static EmbeddingResult[] Vectors(string[] texts) =>
        texts.Select(text => new EmbeddingResult([(float)text[0], text.Length], 3, false)).ToArray();

    private static async Task QueueExpiration()
    {
        using var dispatcher = Create(queue: 1, timeout: 300);
        using var gate = new SemaphoreSlim(1, 1);
        using var cancel = new CancellationTokenSource();
        var started = Signal();
        var release = Signal();
        async Task<IReadOnlyList<EmbeddingResult>> Block(string[] inputs, CancellationToken ct)
        {
            started.TrySetResult();
            await release.Task.WaitAsync(ct);
            return Vectors(inputs);
        }
        Task<IResult> Run(DefaultHttpContext context) =>
            dispatcher.Run(new(Model, "a"), context, default, gate, 512, Block);
        var active = Run(new());
        await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
        var pending = Run(new() { RequestAborted = cancel.Token });
        var busy = new DefaultHttpContext();
        await Status(Run(busy), 429);
        Check(busy.Response.Headers.RetryAfter == "1", "Missing retry hint");
        cancel.Cancel();
        await Cancelled(pending);
        await Status(Run(new()), 504);
        release.SetResult();
        await Status(active, 200);
        await Drained(dispatcher, gate);
        await Status(Run(new()), 200);
        await Drained(dispatcher, gate);
        Check(dispatcher.Snapshot() is { Expired: 1, Rejected: 1 }, "Wrong capacity counters");
    }

    private static async Task BatchIsolation()
    {
        using var dispatcher = Create();
        using var gate = new SemaphoreSlim(0, 1);
        using var generation = new CancellationTokenSource();
        using var client = new CancellationTokenSource();
        var started = Signal();
        var release = Signal();
        async Task<IReadOnlyList<EmbeddingResult>> RunBatch(string[] texts, CancellationToken token)
        {
            Check(texts.SequenceEqual(["a", "b", "b", "c"]), "Batch order or duplicates");
            started.SetResult();
            await release.Task.WaitAsync(token);
            return Vectors(texts);
        }
        string[] inputs = ["a", "b", "b", "c"];
        var contexts = inputs.Select(_ => new DefaultHttpContext()).ToArray();
        contexts[0].RequestAborted = client.Token;
        var requests = inputs.Select((s, i) =>
            dispatcher.Run(new(Model, s), contexts[i], generation.Token, gate, 512, RunBatch)).ToArray();
        gate.Release();
        await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
        client.Cancel();
        await Cancelled(requests[0]);
        release.SetResult();
        for (int i = 1; i < requests.Length; i++)
        {
            await Status(requests[i], 200);
            var vector = (Embedding)((IValueHttpResult)await requests[i]).Value!;
            Check(vector.Vector[0] == inputs[i][0], "Cross-request vector");
            var headers = contexts[i].Response.Headers;
            Check(headers["X-Maomi-Batch-Size"] == "4" && headers["X-Maomi-Batch-Tokens"] == "12" &&
                headers["X-Maomi-Tokens"] == "3" && headers["X-Maomi-Truncated"] == "0", "Bad batch headers");
        }
        await Drained(dispatcher, gate);
        Check(dispatcher.Snapshot() is { Batches: 1, SubmittedVectors: 4 }, "Batch work accounting");
    }

    private static async Task UnloadAndRetry()
    {
        using var dispatcher = Create();
        using var gate = new SemaphoreSlim(1, 1);
        using var old = new CancellationTokenSource();
        using var renewed = new CancellationTokenSource();
        var started = Signal();
        async Task<IReadOnlyList<EmbeddingResult>> Block(string[] texts, CancellationToken token)
        {
            started.TrySetResult();
            await Task.Delay(Timeout.Infinite, token);
            throw new InvalidOperationException();
        }
        var active = dispatcher.Run(new(Model, "first"), new DefaultHttpContext(), old.Token, gate, 512, Block);
        await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
        var waiting = dispatcher.Run(new(Model, "second"), new DefaultHttpContext(), old.Token, gate, 512, Block);
        old.Cancel();
        await Status(waiting, 409);
        await Status(active, 409);
        await Drained(dispatcher, gate);
        await Status(dispatcher.Run(new(Model, "late"), new DefaultHttpContext(), old.Token, gate, 512, Block), 409);
        await Status(dispatcher.Run(new(Model, "new"), new DefaultHttpContext(), renewed.Token, gate, 512,
            (texts, _) => Task.FromResult<IReadOnlyList<EmbeddingResult>>(Vectors(texts))), 200);
        await Drained(dispatcher, gate);
    }

    private static async Task Priority()
    {
        using var dispatcher = Create(batch: 1);
        using var gate = new SemaphoreSlim(0, 1);
        var order = new List<char>();
        Runner execute = (texts, _) =>
        {
            order.Add(texts.Single()[0]);
            return Task.FromResult<IReadOnlyList<EmbeddingResult>>(Vectors(texts));
        };
        string[] inputs = ["1", new string('L', 600), "2", "3", "4", "5", "6"];
        var requests = inputs.Select(s =>
            dispatcher.Run(new(Model, s), new DefaultHttpContext(), default, gate, 512, execute)).ToArray();
        gate.Release();
        await Task.WhenAll(requests).WaitAsync(TimeSpan.FromSeconds(5));
        Check(order.SequenceEqual("1234L56"), "Long request starved or short lane not preferred");
        await Drained(dispatcher, gate);
    }

    private static async Task FailedBatch()
    {
        using var dispatcher = Create();
        using var gate = new SemaphoreSlim(0, 1);
        int calls = 0;
        Runner fail = (texts, _) =>
        {
            calls++;
            if (calls == 1) throw new InvalidDataException();
            return Task.FromResult<IReadOnlyList<EmbeddingResult>>(Vectors(texts));
        };
        Task<IResult> Run() => dispatcher.Run(new(Model, "a"), new DefaultHttpContext(), default, gate, 512, fail);
        Task<IResult>[] rows = [Run(), Run()];
        gate.Release();
        foreach (var row in rows)
        {
            try { await row.WaitAsync(TimeSpan.FromSeconds(5)); throw new InvalidOperationException("Partial success"); }
            catch (InvalidDataException) { }
        }
        await Drained(dispatcher, gate);
        await Status(Run(), 200);
        await Drained(dispatcher, gate);
        Check(calls == 2, "Unexpected implicit retry");
    }

    private static async Task BatchBounds()
    {
        using var dispatcher = Create();
        using var gate = new SemaphoreSlim(0, 1);
        using var current = new CancellationTokenSource();
        using var other = new CancellationTokenSource();
        // Two 128-token bounds fit 32,768 attention pairs. The third must run separately.
        var batches = new List<int>();
        Runner run = (texts, _) =>
        {
            batches.Add(texts.Length);
            Check(texts.All(t => t[0] == texts[0][0]), "Generations mixed");
            return Task.FromResult<IReadOnlyList<EmbeddingResult>>(Vectors(texts));
        };
        Task<IResult> Row(char c, CancellationToken token) =>
            dispatcher.Run(new(Model, new string(c, 126)), new DefaultHttpContext(), token, gate, 512, run);
        Task<IResult>[] tasks = [Row('a', current.Token), Row('b', other.Token), Row('a', current.Token), Row('a', current.Token)];
        gate.Release();
        await Task.WhenAll(tasks).WaitAsync(TimeSpan.FromSeconds(5));
        Check(batches.SequenceEqual([2, 1, 1]), "Bad attention limit");
        await Drained(dispatcher, gate);

        Runner over = (_, _) => throw new Maomi.LLM.Runtime.EngineException(
            Maomi.LLM.Runtime.EngineError.BudgetExceeded, "No space", "memory");
        await Status(dispatcher.Run(new(Model, "a"), new DefaultHttpContext(), current.Token, gate, 512, over), 429);
        await Drained(dispatcher, gate);
        await Status(Row('a', current.Token), 200);
        await Drained(dispatcher, gate);
    }

    private static async Task JevEmbedBounds()
    {
        using var dispatcher = Create(jevBatch: true);
        using var gate = new SemaphoreSlim(0, 1);
        var batches = new List<string[]>();
        Runner run = (texts, _) =>
        {
            batches.Add(texts);
            return Task.FromResult<IReadOnlyList<EmbeddingResult>>(Vectors(texts));
        };
        // Include all whitespace and one EOS. 42 Han characters fit, 43 do not.
        string[] texts = ["a", new string(' ', 128), new string('中', 42), new string('中', 43), "b"];
        var tasks = texts.Select(s => dispatcher.Run(new("jevembed-kalm-mini", s),
            new DefaultHttpContext(), default, gate, 512, run)).ToArray();
        gate.Release();
        foreach (var task in tasks) await Status(task, 200);
        await Drained(dispatcher, gate);
        Check(batches.Count == 3 && batches[0].SequenceEqual([texts[0], texts[2], texts[4]]) &&
            batches[1].Single() == texts[1] && batches[2].Single() == texts[3], "Incorrect byte BPE scheduling");
    }

    private static async Task AllCancelled()
    {
        using var dispatcher = Create();
        using var gate = new SemaphoreSlim(0, 1);
        using var client = new CancellationTokenSource();
        var started = Signal();
        async Task<IReadOnlyList<EmbeddingResult>> Block(string[] rows, CancellationToken ct)
        {
            Check(rows.Length == 2, "Expected a pair");
            started.SetResult();
            await Task.Delay(Timeout.Infinite, ct);
            throw new InvalidOperationException();
        }
        Task<IResult> Run() => dispatcher.Run(new(Model, "a"), new DefaultHttpContext { RequestAborted = client.Token },
            default, gate, 512, Block);
        var first = Run();
        var second = Run();
        gate.Release();
        await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
        client.Cancel();
        await Cancelled(first);
        await Cancelled(second);
        await Drained(dispatcher, gate);
    }

    private static async Task Burst(bool balance, int expected)
    {
        using var dispatcher = Create(workers: 2, balance: balance);
        using var gate = new SemaphoreSlim(0, 2);
        var first = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);
        var release = Signal();
        async Task<IReadOnlyList<EmbeddingResult>> RunBatch(string[] texts, CancellationToken ct)
        {
            first.TrySetResult(texts.Length);
            await release.Task.WaitAsync(ct);
            return Vectors(texts);
        }
        var rows = Enumerable.Range(0, 8).Select(i => dispatcher.Run(new(Model, i.ToString()),
            new DefaultHttpContext(), default, gate, 512, RunBatch)).ToArray();
        Check(dispatcher.Snapshot() is { Running: 2, Queued: 6 }, "Expected two reserved workers");
        gate.Release();
        Check(await first.Task.WaitAsync(TimeSpan.FromSeconds(5)) == expected, "Unbalanced burst");
        gate.Release();
        release.SetResult();
        for (int i = 0; i < rows.Length; i++)
        {
            await Status(rows[i], 200);
            var result = (Embedding)((IValueHttpResult)await rows[i]).Value!;
            Check(result.Vector[0] == '0' + i, "Burst result mismatch");
        }
        for (int i = 0; i < 500 && dispatcher.Snapshot().Running != 0; i++) await Task.Delay(10);
        Check(dispatcher.Snapshot() is { Running: 0, Queued: 0, SubmittedVectors: 8, ControlledBytes: 0 }
            && gate.CurrentCount == 2, "Burst leaked capacity");
    }

    private static async Task LongQueue(int longWorkers, bool aged, int expectPasses, bool cancelOnlyLong = false)
    {
        using var dispatcher = Create(workers: 2, batch: 1, longWorkers: longWorkers);
        using var gate = new SemaphoreSlim(2, 2);
        using var cancelled = new CancellationTokenSource();
        var hold = Signal();
        var next = Signal();
        var started = Signal();
        var order = new List<char>();
        async Task<IReadOnlyList<EmbeddingResult>> Run(string[] texts, CancellationToken ct)
        {
            char key = texts.Single()[0];
            if (key == 'A') await hold.Task.WaitAsync(ct);
            else if (key == 'B')
            {
                started.SetResult();
                await next.Task.WaitAsync(ct);
            }
            else order.Add(key);
            return Vectors(texts);
        }
        Task<IResult> Submit(char key)
        {
            bool isLong = char.IsUpper(key) && !(key == 'A' && cancelOnlyLong);
            var context = new DefaultHttpContext();
            if (key == 'B') context.RequestAborted = cancelled.Token;
            return dispatcher.Run(new(Model, new string(key, isLong ? 200 : 1)), context, default, gate, 512, Run);
        }
        var first = Submit('A');
        var second = Submit('B');
        await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Check(gate.CurrentCount == 0, "Document-only load left a worker unused");
        var tail = "Labcdefghijklm".Select(Submit).ToArray();
        if (aged) await Task.Delay(250);
        if (cancelOnlyLong) cancelled.Cancel();
        else next.SetResult();
        await Task.WhenAll(tail).WaitAsync(TimeSpan.FromSeconds(5));
        hold.SetResult();
        await Status(first, 200);
        if (cancelOnlyLong) await Cancelled(second);
        else await Status(second, 200);
        Check(order.IndexOf('L') == expectPasses && order.Where(char.IsLower).SequenceEqual("abcdefghijklm"),
            $"Unexpected long queue order {new string(order.ToArray())}");
        for (int i = 0; i < 500 && dispatcher.Snapshot().Running != 0; i++) await Task.Delay(10);
        Check(dispatcher.Snapshot() is { Running: 0, Queued: 0, ControlledBytes: 0, SubmittedVectors: 16 }
            && gate.CurrentCount == 2, "Long queue leaked a slot or reservation");
        Console.WriteLine($"PASS longWorkers={longWorkers} aged={aged} cancelled={cancelOnlyLong} order={new string(order.ToArray())}");
    }

    private static async Task Real(string root, string id, bool packed)
    {
        using var dispatcher = Create(packed: packed, jevBatch: packed);
        using var gate = new SemaphoreSlim(0, 1);
        var path = Path.Combine(root, id, ModelCatalog.Get(id).Entry);
        var adapter = dispatcher.Find(id)!;
        await using (var host = (EmbeddingHost)adapter.Load(path, default))
        {
            if (EmbeddingHost.IsJevEmbed(id))
                Check(host.BatchTokens == (packed ? 512 : 0), "Unexpected JevEmbed opt-in");
            string[] texts = host.BatchTokens > 0
                ? ["订单 123", "why?", "a", "a", "more tokens", "支付失败", "hello", "yes", "tail"]
                : ["test"];
            var requests = texts.Select(input =>
                dispatcher.Run(new(id, input), new DefaultHttpContext(), default, gate, host.BatchTokens, host.Execute)).ToArray();
            gate.Release();
            for (int i = 0; i < requests.Length; i++)
            {
                await Status(requests[i], 200);
                var actual = (Embedding)((IValueHttpResult)await requests[i]).Value!;
                await gate.WaitAsync();
                try
                {
                    var expected = (await host.Execute([texts[i]], default)).Single();
                    Check(expected.Vector.Count == actual.Vector.Length &&
                        expected.Vector.Zip(actual.Vector).All(p => Math.Abs(p.First - p.Second) <= .0001),
                        $"Wrong vector for {id}, row {i}");
                }
                finally { gate.Release(); }
            }
            await Drained(dispatcher, gate, null);
            Check(host.BatchTokens == 0 || dispatcher.Snapshot().Batches == 2, "Missing 8 + 1 dispatch");
            Console.WriteLine($"PASS {id} packed={packed} {dispatcher.Snapshot()}");
        }
        await Drained(dispatcher, gate);
    }

    private static async Task ReuseAcrossModels(string root)
    {
        using var dispatcher = Create(workers: 2, packed: true);
        EmbeddingHost Load(string id) => (EmbeddingHost)dispatcher.Find(id)!.Load(
            Path.Combine(root, id, ModelCatalog.Get(id).Entry), default);
        await using (var bge = Load(Model))
        await using (var mini = Load("minilm-l6-v2"))
        {
            string[] texts = ["支付失败", "where is my order?"];
            var expected = new Dictionary<(EmbeddingHost, string), IReadOnlyList<float>>();
            foreach (var host in new[] { bge, mini })
                foreach (var text in texts)
                    expected.Add((host, text), (await host.Execute([text], default))[0].Vector);
            async Task Verify(EmbeddingHost host, string[] input)
            {
                var output = await host.Execute(input, default);
                Check(input.Length == output.Count, "Wrong number of pooled outputs");
                for (int i = 0; i < input.Length; i++)
                {
                    var want = expected[(host, input[i])];
                    var got = output[i].Vector;
                    Check(got.Count == want.Count && want.Zip(got).All(p => Math.Abs(p.First-p.Second) <= .0001),
                        "Pooled session returned a different model, role or input");
                }
            }
            for (int i = 0; i < 3; i++)
            {
                await Task.WhenAll(Verify(bge, texts), Verify(bge, [texts[1]]));
                await Task.WhenAll(Verify(mini, [texts[0]]), Verify(mini, texts));
                await Task.WhenAll(Verify(bge, [texts[0]]), Verify(mini, [texts[1]]));
            }
            Check(dispatcher.Snapshot().PeakCompute <= 2, "Shared CPU limit exceeded");
        }
        Check(dispatcher.Snapshot().ControlledBytes == 0, "Idle sessions leaked on unload");
        Console.WriteLine("PASS two workers, alternating model instances, alternating single/batch sessions");
    }
}
