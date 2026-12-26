using System.Diagnostics;
using System.Globalization;
using Maomi.LLM.Runtime;
using Maomi.LLM.Runtime.Models.Translation.IndexTranslate;
using Maomi.LLM.Runtime.Models.Translation.QingYi;

namespace Maomi.LLM.Web;

internal sealed partial class ModelService
{
    private readonly int _translationCores = Math.Min(4, Environment.ProcessorCount);
    private readonly int _translationCapacity, _translationTimeout, _translationBatchSize;
    private readonly LinkedList<Translation> _pending = new();
    private Slot? _runningTranslation;
    private int _inUse;

    private sealed class Translation(TranslateRequest request, Slot slot, CancellationToken client, CancellationToken generation)
    {
        internal readonly TranslateRequest Request = request;
        internal readonly Slot Model = slot;
        internal readonly CancellationToken Client = client, Generation = generation;
        internal readonly long Start = Stopwatch.GetTimestamp();
        internal readonly TaskCompletionSource<IResult> Completion = new(TaskCreationOptions.RunContinuationsAsynchronously);
        internal double? QueueMs;
        internal int BatchSize;
        internal double Elapsed => Stopwatch.GetElapsedTime(Start).TotalMilliseconds;
    }

    private static int ReadLimit(IConfiguration config, string key, int fallback, int min, int max)
    {
        if (config[key] is not string raw) return fallback;
        if (int.TryParse(raw, out int value) && value >= min && value <= max) return value;
        throw new InvalidOperationException($"{key} must be between {min} and {max}.");
    }

    public async Task<IResult> Translate(TranslateRequest request, HttpContext context)
    {
        if (string.IsNullOrWhiteSpace(request.Model)) return Results.BadRequest();
        if (!_slots.TryGetValue(request.Model, out var slot)) return Results.NotFound();
        if (slot.Adapter.Task != "translations" || string.IsNullOrWhiteSpace(request.Input) || request.Input.Length > 8192 ||
            string.IsNullOrWhiteSpace(request.Source) || request.Source.Length > 32 ||
            string.IsNullOrWhiteSpace(request.Target) || request.Target.Length > 32) return BadInput();
        var client = context.RequestAborted;
        Translation job;
        lock (slot)
        {
            if (slot.Status.State != "active" || slot.Waiting is null) return Results.Conflict();
            job = new(request, slot, client, slot.Waiting.Token);
        }

        using var waiting = CancellationTokenSource.CreateLinkedTokenSource(client, job.Generation);
        waiting.CancelAfter(_translationTimeout);
        LinkedListNode<Translation> node;
        lock (_pending)
        {
            node = _pending.AddLast(job);
            Dispatch();
            if (_pending.Count > _translationCapacity && node.List is not null)
            {
                _pending.Remove(node);
                return Results.StatusCode(StatusCodes.Status429TooManyRequests);
            }
        }
        using var cancel = waiting.Token.Register(() =>
        {
            lock (_pending)
            {
                if (node.List is null) return;
                _pending.Remove(node);
                Expire(job);
                Dispatch();
            }
        });
        var response = await job.Completion.Task.WaitAsync(client);
        context.Response.Headers["X-Maomi-Queue-Ms"] = (job.QueueMs ?? job.Elapsed).ToString("F3", CultureInfo.InvariantCulture);
        context.Response.Headers["X-Maomi-Batch-Size"] = job.BatchSize.ToString(CultureInfo.InvariantCulture);
        return response;
    }

    private static void Expire(Translation job)
    {
        if (job.Client.IsCancellationRequested) job.Completion.TrySetCanceled(job.Client);
        else job.Completion.TrySetResult(job.Generation.IsCancellationRequested ? Results.Conflict() :
            Results.StatusCode(StatusCodes.Status504GatewayTimeout));
    }

    // Each model owns a separate CPU scheduler. Only one model may use the shared
    // core budget at a time. Admit compatible sessions until the FIFO head changes.
    private void Dispatch()
    {
        while (_pending.First is { } head)
        {
            var job = head.Value;
            var slot = job.Model;
            if (job.Generation.IsCancellationRequested || job.Client.IsCancellationRequested || job.Elapsed >= _translationTimeout)
            {
                _pending.RemoveFirst();
                Expire(job);
                continue;
            }
            if (_runningTranslation is not null && _runningTranslation != slot) return;
            if (_inUse >= slot.Parallelism) return;
            _pending.RemoveFirst();
            _runningTranslation = slot;
            _inUse++;
            _ = Task.Run(() => ExecuteTranslation(job));
        }
    }

    private async Task ExecuteTranslation(Translation first)
    {
        var slot = first.Model;
        var jobs = new List<Translation>(3) { first };
        bool leased = false;
        try
        {
            await slot.Gate.WaitAsync(first.Generation);
            leased = true;
            first.QueueMs = first.Elapsed;
            if (first.QueueMs >= _translationTimeout)
            {
                Expire(first);
                return;
            }
            first.Generation.ThrowIfCancellationRequested();
            first.Client.ThrowIfCancellationRequested();
            if (slot.Handle is TranslationBatchModel { Continuous: { } continuous })
            {
                // Only the initial job has left the FIFO before the runtime asks
                // for work. Until that first pull, the outer catch still owns it.
                await continuous.DrainAsync(() =>
                {
                    var next = jobs.Count > 0 ? first : TakeNext(first);
                    if (next is null) return null;
                    var request = next.Request;
                    var item = new IndexTranslateTranslationItem(new(request.Input, request.Source, request.Target), next.Client);
                    _ = ReplyAsync(next, item);
                    jobs.Clear();
                    return item;
                }, first.Generation);
                return;
            }
            if (slot.Handle is TranslationBatchModel or QingYiTranslator)
            {
                if (_translationBatchSize > 1) CollectPeers(jobs);
                foreach (var job in jobs) job.BatchSize = jobs.Count;
                // The native batch is atomic. A disconnected lane relinquishes its
                // response immediately. Stop the computation once every lane has left.
                using var stop = CancellationTokenSource.CreateLinkedTokenSource(first.Generation);
                var registrations = new List<CancellationTokenRegistration>(jobs.Count);
                try
                {
                    int remaining = jobs.Count;
                    foreach (var job in jobs)
                        registrations.Add(job.Client.Register(() =>
                        {
                            if (Interlocked.Decrement(ref remaining) == 0) stop.Cancel();
                        }));
                    if (slot.Handle is QingYiTranslator q)
                    {
                        var r = first.Request;
                        IReadOnlyList<QingYiTranslationResult> results = jobs.Count == 1
                            ? [q.Run(r.Input, r.Source, r.Target, cancellationToken: stop.Token)]
                            : q.RunBatch(jobs.Select(job => job.Request.Input).ToArray(), r.Source, r.Target, cancellationToken: stop.Token);
                        for (int i = 0; i < jobs.Count; i++)
                            jobs[i].Completion.TrySetResult(TranslationBatchModel.Response(results[i].Text, results[i].ReachedTokenLimit));
                    }
                    else
                    {
                        var model = (TranslationBatchModel)slot.Handle;
                        var outputs = await model.Translate(jobs.Select(x => x.Request).ToArray(), stop.Token);
                        for (int i = 0; i < jobs.Count; i++)
                            jobs[i].Completion.TrySetResult(outputs[i]);
                    }
                }
                finally { foreach (var registration in registrations) registration.Dispose(); }
            }
            else
            {
                using var stop = CancellationTokenSource.CreateLinkedTokenSource(first.Client, first.Generation);
                first.BatchSize = 1;
                var model = (SmallTranslationModel)slot.Handle!;
                first.Completion.TrySetResult(await model.Translate(first.Request, stop.Token));
            }
        }
        catch (OperationCanceledException)
        {
            foreach (var job in jobs) Expire(job);
        }
        catch (Exception error)
        {
            foreach (var job in jobs)
            {
                if (InvalidTranslation(error)) job.Completion.TrySetResult(BadInput());
                else job.Completion.TrySetException(error);
            }
        }
        finally
        {
            if (leased) slot.Gate.Release();
            lock (_pending)
            {
                if (--_inUse == 0) _runningTranslation = null;
                Dispatch();
            }
        }
    }

    private Translation? TakeNext(Translation first)
    {
        lock (_pending)
        {
            while (_pending.First is { Value: var next })
            {
                if (next.Model != first.Model || next.Generation != first.Generation) return null;
                _pending.RemoveFirst();
                next.QueueMs = next.Elapsed;
                if (!next.Client.IsCancellationRequested && !next.Generation.IsCancellationRequested &&
                    next.QueueMs < _translationTimeout) return next;
                Expire(next);
            }
            return null;
        }
    }

    // Every accepted item has its own terminal task, including on runtime abort.
    // Do not retain completed requests until the model lease is released.
    private static async Task ReplyAsync(Translation job, IndexTranslateTranslationItem item)
    {
        try
        {
            var result = await item.Completion;
            job.BatchSize = item.PeakBatchSize;
            job.Completion.TrySetResult(TranslationBatchModel.Response(result.Text, result.ReachedTokenLimit));
        }
        catch (OperationCanceledException) { Expire(job); }
        catch (Exception error)
        {
            if (InvalidTranslation(error)) job.Completion.TrySetResult(BadInput());
            else job.Completion.TrySetException(error);
        }
    }

    private static bool InvalidTranslation(Exception error) => InvalidInput(error) ||
        error is EngineException { Code: EngineError.UnsupportedProfile, ObjectName: "language" };

    private static int CountTokens(Translation job)
    {
        var request = job.Request;
        return job.Model.Handle switch
        {
            QingYiTranslator q => q.CountInputTokens(request.Input, request.Source, request.Target, job.Client),
            TranslationBatchModel model => model.Count(request, job.Client),
            _ => throw new InvalidOperationException()
        };
    }

    private void CollectPeers(List<Translation> jobs)
    {
        var first = jobs[0];
        int limit = first.Model.Handle is QingYiTranslator ? 2 : _translationBatchSize;
        lock (_pending) if (_pending.Count == 0) return;
        int tokens = CountTokens(first);
        if (tokens > 192) return;
        int total = tokens;
        while (jobs.Count < limit)
        {
            LinkedListNode<Translation>? node;
            lock (_pending) node = _pending.First;
            if (node is null) return;
            var peer = node.Value;
            if (first.Model != peer.Model || first.Generation != peer.Generation ||
                first.Request.Source != peer.Request.Source || first.Request.Target != peer.Request.Target) return;
            int count;
            try { count = CountTokens(peer); }
            catch (Exception ex) when (InvalidTranslation(ex) || ex is OperationCanceledException) { return; }
            if (count > 192 || total + count > 384 || Math.Max(count, tokens) > 2 * Math.Min(count, tokens)) return;
            lock (_pending)
            {
                if (node.List is null) continue;
                if (peer.Elapsed >= _translationTimeout || peer.Generation.IsCancellationRequested || peer.Client.IsCancellationRequested) return;
                _pending.Remove(node);
                peer.QueueMs = peer.Elapsed;
                jobs.Add(peer);
                total += count;
            }
        }
    }
}
